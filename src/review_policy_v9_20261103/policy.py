"""No truth labels, dynamic threshold tuning, or implicit safe-normal fallback.

An automatic_candidate is only a model proposal in a shadow-mode prototype.
Queue capacity limits human work; it cannot turn unreviewed cases into reliable
decisions. Callers must preserve deferred states rather than drop them.
"""
from dataclasses import asdict,dataclass,replace
import math
from numbers import Real
from typing import Callable,Iterable,Optional

CLASSES=('normal','sqli','xss','command_injection','path_traversal')

@dataclass(frozen=True)
class ReviewItem:
    request_id:str
    predicted_label:Optional[str]
    uncertainty_score:float
    novelty_score:Optional[float]=None
    supported:bool=True

@dataclass(frozen=True)
class ReviewConfig:
    policy_id:str
    uncertainty_name:str
    threshold:float
    novelty_threshold:Optional[float]=None
    require_novelty:bool=False

@dataclass(frozen=True)
class ReviewDecision:
    request_id:str
    predicted_label:Optional[str]
    automatic_label:Optional[str]
    disposition:str
    reasons:tuple
    uncertainty_score:float
    novelty_score:Optional[float]

@dataclass(frozen=True)
class ReviewResult:
    schema:str
    policy_id:str
    mode:str
    status:str
    threshold:float
    uncertainty_name:str
    novelty_threshold:Optional[float]
    capacity:Optional[int]
    input_count:int
    review_requested_count:int
    queued_count:int
    overflow_count:int
    automatic_candidate_count:int
    decisions:tuple
    recommendations:tuple

    def to_dict(self):return asdict(self)

def _finite(value,name):
    if isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value<0:
        raise ValueError(name+' must be a finite nonnegative score')

def _validate(items,config):
    if not isinstance(config.policy_id,str) or not config.policy_id.strip():raise ValueError('policy_id required')
    if config.uncertainty_name not in ('msp','mi','custom'):raise ValueError('Explicit uncertainty_name required')
    if not isinstance(config.require_novelty,bool):raise ValueError('require_novelty must be boolean')
    _finite(config.threshold,'threshold')
    if config.novelty_threshold is not None:_finite(config.novelty_threshold,'novelty_threshold')
    if config.require_novelty and config.novelty_threshold is None:raise ValueError('require_novelty requires a threshold')
    ids=set()
    for item in items:
        if not isinstance(item,ReviewItem):raise TypeError('Only ReviewItem; truth-label fields are not accepted')
        if not isinstance(item.request_id,str) or not item.request_id:raise ValueError('Stable request_id required')
        if item.request_id in ids:raise ValueError('Duplicate request_id; resolve upstream identity before routing')
        ids.add(item.request_id)
        if item.predicted_label is not None and not isinstance(item.predicted_label,str):raise ValueError('predicted_label must be a string or None')
        _finite(item.uncertainty_score,'uncertainty_score')
        if item.novelty_score is not None:_finite(item.novelty_score,'novelty_score')
        if not isinstance(item.supported,bool):raise ValueError('supported must be boolean')

def _initial_decisions(items,config):
    answer=[]
    for item in items:
        reasons=[]
        if not item.supported or item.predicted_label not in CLASSES:reasons.append('unsupported')
        if config.require_novelty and item.novelty_score is None:reasons.append('novelty_unavailable')
        if config.novelty_threshold is not None and item.novelty_score is not None and item.novelty_score>config.novelty_threshold:
            reasons.append('novelty')
        if item.uncertainty_score>config.threshold:reasons.append('uncertainty')
        answer.append(ReviewDecision(item.request_id,item.predicted_label,None if reasons else item.predicted_label,
           'review_requested' if reasons else 'automatic_candidate',tuple(reasons),float(item.uncertainty_score),None if item.novelty_score is None else float(item.novelty_score)))
    return answer

def fixed_threshold_route(items,config):
    """Apply a frozen score threshold; no review-volume promise is made."""
    items=list(items);_validate(items,config);decisions=_initial_decisions(items,config)
    required=sum(d.disposition=='review_requested' for d in decisions)
    return ReviewResult('review-policy-v9-1',config.policy_id,'fixed_threshold','review_required' if required else 'ok',
        float(config.threshold),config.uncertainty_name,None if config.novelty_threshold is None else float(config.novelty_threshold),None,len(items),required,0,0,len(items)-required,
        tuple(decisions),('Review requested items before relying on their model labels.',
        'automatic_candidate is a shadow-mode model proposal, not a safety guarantee.'))

def capacity_limited_route(items,config,capacity):
    """Queue at most capacity fixed-threshold candidates; explicitly defer overflow.

    Unsupported/missing-novelty cases take priority, then novelty-triggered cases,
    then uncertainty score. Equal scores use request_id, independent of input order.
    This ranks an offline window; a persistent live queue must enforce its own
    window/backpressure and deduplicated identity policy.
    """
    if isinstance(capacity,bool) or not isinstance(capacity,int) or capacity<0:raise ValueError('capacity must be a nonnegative integer')
    base=fixed_threshold_route(items,config)
    review=[d for d in base.decisions if d.disposition=='review_requested']
    def priority(d):
        unsupported='unsupported' in d.reasons or 'novelty_unavailable' in d.reasons
        novelty='novelty' in d.reasons
        return (-int(unsupported),-int(novelty),-(d.novelty_score if novelty else 0.),-d.uncertainty_score,d.request_id)
    queued={d.request_id for d in sorted(review,key=priority)[:capacity]}
    decisions=[]
    for d in base.decisions:
        if d.disposition!='review_requested':decisions.append(d);continue
        if d.request_id in queued:disposition='review_queued'
        elif 'unsupported' in d.reasons:disposition='deferred_unsupported'
        elif 'novelty_unavailable' in d.reasons:disposition='deferred_novelty_unavailable'
        else:disposition='deferred_capacity'
        decisions.append(replace(d,automatic_label=None,disposition=disposition))
    overflow=len(review)-len(queued)
    return replace(base,mode='capacity_limited_queue',status='capacity_exceeded' if overflow else base.status,
        capacity=capacity,queued_count=len(queued),overflow_count=overflow,decisions=tuple(decisions),
        recommendations=(('Defer unsupported or unreviewed items; retain them in a durable queue or apply backpressure.',
                          'Do not convert overflow to automatic normal or silently raise the uncertainty threshold.',
                          'Review thresholds and capacity are separate controls; no labels are used during routing.') if overflow else
                         ('Queued items require review; automatic_candidate remains a model proposal.',)))

@dataclass(frozen=True)
class NoveltyResult:
    score:float
    known_unique_ngrams:int
    total_unique_ngrams:int
    has_known_feature:bool
    kind:str='unseen_unique_ngram_fraction_not_error_probability'

def vocabulary_novelty(text:str,vocabulary,analyzer:Callable[[str],Iterable[str]]):
    """Request-only heuristic against a train-fitted vocabulary; no fitting here.

    High coverage does not imply an in-distribution or correct request. Familiar
    character ngrams can form a completely new or harmful semantic construction.
    """
    if not isinstance(text,str):raise TypeError('text must be a string')
    grams=set(analyzer(text));known=sum(g in vocabulary for g in grams)
    return NoveltyResult(1-known/len(grams) if grams else 1.,known,len(grams),known>0)
