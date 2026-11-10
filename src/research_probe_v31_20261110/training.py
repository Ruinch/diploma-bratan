"""All 21 fresh fits first; then selection-only choice of seven C values."""
import time
import warnings
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import training_data,selection_data,reuse_state
from .modeling import make_estimator,convergence_eligible,selection_key,load_probe
from src.research_mlp_v24_20261109 import metrics


def fixed_odds15(p):
    p = metrics.probability(p);q = p.copy();q[:,1:] *= 1.5
    return q/q.sum(1,keepdims=True)


def classification(y,p):
    full = metrics.basic(y,p)
    return {k:full[k] for k in ('n','accuracy','confusion','macro_f1_full5','macro_f1_supported',
        'attack_misses','false_alarms','per_class')}


def fit(representation,C):
    cfg = check_protocol();C = float(C);folder = candidate_folder(representation,C)
    absent([folder/'TRAINING_STARTED.json',folder/'head.npz',folder/'train_results.json'])
    if any((RUN/name).exists() for name in ('ALL_FITS_COMPLETE.json','TRAINING_COMPLETE.json','CALIBRATION_COMPLETE.json')):
        raise ValueError('No fitting after the declared fitting stage')
    x,y,w,_ = training_data(representation)
    write(folder/'TRAINING_STARTED.json',{'created_utc':now(),'representation':representation,'C':C,
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'reuse_sha256':sha(RUN/'REUSE.json'),
        'new_head_fresh_fit':True,'no_warm_start':True,'fit_n':len(y)})
    estimator = make_estimator(C,max_iter=cfg['training']['max_iter'],tol=cfg['training']['tol'])
    began = time.perf_counter()
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter('always')
            estimator.fit(x,y,sample_weight=w)
        solver_seconds = time.perf_counter()-began
        if not np.array_equal(estimator.classes_,np.arange(5)):raise ValueError('Probe lost a class')
        raw = estimator.predict_proba(x)
        metric = metrics.basic(y,raw)
        weighted_ce = float(-np.sum(w*np.log(np.clip(raw[np.arange(len(y)),y],metrics.EPS,1-metrics.EPS)))/len(y))
        penalty = float(np.square(estimator.coef_).sum()/(2*C*len(y)))
    categories = [type(item.message).__name__ for item in recorded]
    eligible = convergence_eligible(estimator.n_iter_,categories,cfg['training']['max_iter'])
    if not np.isfinite(estimator.coef_).all() or not np.isfinite(estimator.intercept_).all():raise ArithmeticError('Nonfinite fitted head')
    save_npz(folder/'head.npz',coef=estimator.coef_,intercept=estimator.intercept_,classes=estimator.classes_)
    write(folder/'train_results.json',{'schema':'v31-probe-fit-1','created_utc':now(),
        'representation':representation,'C':C,'protocol_sha256':sha(RUN/'PROTOCOL.json'),
        'reuse_sha256':sha(RUN/'REUSE.json'),'head_sha256':sha(folder/'head.npz'),
        'fit_n':len(y),'dimension':x.shape[1],'weights_sum':float(w.sum()),
        'n_iter':estimator.n_iter_.tolist(),'eligible':eligible,
        'warnings':[{'category':type(item.message).__name__,'message':str(item.message)} for item in recorded],
        'solver_seconds':solver_seconds,'worker_seconds':time.perf_counter()-began,
        'fit_raw':metric,'fit_fixed_odds15':classification(y,fixed_odds15(raw)),
        'fit_metrics_used_for_selection':False,'selection_predictions_performed':False,
        'objective_meanN':{'weighted_CE':weighted_ce,'coefficient_L2':penalty,'sum':weighted_ce+penalty,
            'coefficient':'1/(2*C*N)','intercept_penalized':False},
        'new_data_rows':0,'sample_weight_risk_matches_other_representations':True})
    print('V31_FIT_COMPLETE',representation,C,'eligible',eligible,'iterations',estimator.n_iter_.tolist(),flush=True)


def _fit_receipts():
    protocol_sha = sha(RUN/'PROTOCOL.json');records = {}
    for representation in REPRESENTATIONS:
        for C in C_GRID:
            folder = candidate_folder(representation,C);result = read(folder/'train_results.json')
            if (result['protocol_sha256'] != protocol_sha or result['reuse_sha256'] != sha(RUN/'REUSE.json') or
                result['representation'] != representation or result['C'] != C or result['fit_n'] != 99480 or
                result['head_sha256'] != sha(folder/'head.npz') or result['selection_predictions_performed']):
                raise ValueError('Changed or incompatible completed fit')
            key = representation+'/'+format(C,'g')
            records[key] = {'train_results_sha256':sha(folder/'train_results.json'),
                'head_sha256':sha(folder/'head.npz'),'eligible':result['eligible']}
    return records


def complete_training():
    """Selection is not computed until all 21 immutable fitting receipts exist."""
    cfg = check_protocol();reuse_state()
    destinations = [RUN/'ALL_FITS_COMPLETE.json',RUN/'TRAINING_COMPLETE.json',RUN/'FIT_STOP.json']
    for representation in REPRESENTATIONS:
        destinations.append(representation_folder(representation)/'SELECTED.json')
        for C in C_GRID:destinations.extend(candidate_folder(representation,C)/name for name in ('SELECTION.json','selection_predictions.npz'))
    absent(destinations)
    jobs = _fit_receipts()
    write(RUN/'ALL_FITS_COMPLETE.json',{'schema':'v31-all-fits-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'jobs':jobs,'fit_jobs':21,
        'selection_started':False,'new_fit_rows':0})
    missing = [r for r in REPRESENTATIONS if not any(jobs[r+'/'+format(C,'g')]['eligible'] for C in C_GRID)]
    if missing:
        write(RUN/'FIT_STOP.json',{'created_utc':now(),'reason':'No convergence-eligible C for a representation',
            'representations':missing,'all_fits_complete_sha256':sha(RUN/'ALL_FITS_COMPLETE.json'),
            'no_adaptive_iteration_or_C_budget':True,'no_comparison_claim':True})
        raise RuntimeError('V31 FIT_STOP: at least one representation has no eligible candidate')
    selected = {}
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for representation in REPRESENTATIONS:
            x,y,ids = selection_data(representation);candidates = []
            for C in C_GRID:
                folder = candidate_folder(representation,C);fit_result = read(folder/'train_results.json')
                raw = load_probe(folder/'head.npz').predict_proba(x)
                result = {'schema':'v31-probe-selection-1','representation':representation,'C':C,
                    'protocol_sha256':sha(RUN/'PROTOCOL.json'),'head_sha256':sha(folder/'head.npz'),
                    'all_fits_complete_sha256':sha(RUN/'ALL_FITS_COMPLETE.json'),
                    'eligible':fit_result['eligible'],'raw':metrics.basic(y,raw),
                    'fixed_odds15':classification(y,fixed_odds15(raw))}
                save_npz(folder/'selection_predictions.npz',raw_p=raw,labels=y,ids=ids)
                result['predictions_sha256'] = sha(folder/'selection_predictions.npz')
                write(folder/'SELECTION.json',result)
                if result['eligible']:candidates.append(result)
            best = min(candidates,key=lambda z:selection_key(z['raw'],z['C']))
            folder = candidate_folder(representation,best['C'])
            destination = representation_folder(representation)/'SELECTED.json'
            write(destination,{'schema':'v31-selected-probe-1','representation':representation,'C':best['C'],
                'protocol_sha256':sha(RUN/'PROTOCOL.json'),'all_fits_complete_sha256':sha(RUN/'ALL_FITS_COMPLETE.json'),
                'head_path':relative(folder/'head.npz'),'head_sha256':sha(folder/'head.npz'),
                'selection_sha256':sha(folder/'SELECTION.json'),'selection':best,
                'ranking':cfg['selection']['ranking'],'external_or_fit_metrics_used_for_selection':False})
            selected[representation] = {'C':best['C'],'selected_sha256':sha(destination),'head_sha256':sha(folder/'head.npz')}
            print('V31_SELECTED',representation,best['C'],flush=True)
    write(RUN/'TRAINING_COMPLETE.json',{'schema':'v31-training-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'all_fits_complete_sha256':sha(RUN/'ALL_FITS_COMPLETE.json'),
        'jobs':jobs,'selected':selected,'fit_jobs':21,'new_fit_rows':0,
        'all_21_fits_before_selection':True,'selection_completed_before_calibration':True})


def training_state():
    cfg = check_protocol();complete = read(RUN/'TRAINING_COMPLETE.json')
    if (complete['protocol_sha256'] != sha(RUN/'PROTOCOL.json') or
        complete['all_fits_complete_sha256'] != sha(RUN/'ALL_FITS_COMPLETE.json') or
        complete['jobs'] != _fit_receipts() or set(complete['selected']) != set(REPRESENTATIONS)):
        raise ValueError('Changed training/selection completion')
    for representation,item in complete['selected'].items():
        folder = representation_folder(representation)
        if sha(folder/'SELECTED.json') != item['selected_sha256']:raise ValueError('Changed selected C')
        selected = read(folder/'SELECTED.json');head = physical(ROOT/selected['head_path'])
        if selected['protocol_sha256'] != sha(RUN/'PROTOCOL.json') or sha(head) != item['head_sha256']:raise ValueError('Changed selected head')
        candidate = candidate_folder(representation,item['C'])
        if sha(candidate/'SELECTION.json') != selected['selection_sha256']:raise ValueError('Changed selection result')
        result = read(candidate/'SELECTION.json')
        if sha(candidate/'selection_predictions.npz') != result['predictions_sha256']:raise ValueError('Changed selection predictions')
    return cfg,complete
