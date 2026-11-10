"""Class-weight controls preserving the weak-source multiplier and frozen features."""
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from src.research_v9_20261103.modeling import Network as V9Network,CLASSES

def weights_for(rows,n_http,exponent):
    if exponent not in (0.,.25,.5):raise ValueError('Predeclared exponent required')
    counts=Counter(r['label'] for r in rows[:n_http])
    factors={c:(n_http/(5*counts[c]))**exponent for c in CLASSES}
    weights=np.array([factors[r['label']]*(.25 if r.get('input_unit')=='payload' else 1.) for r in rows],dtype=np.float64)
    weights/=weights.mean()
    return weights,factors

class Network(V9Network):
    """Unchanged V9 gradients; report the stable logit CE instead of clipped proxy."""
    def loss_gradient(self,x,y,mask,weight_decay,sample_weight=None):
        _,grads=super().loss_gradient(x,y,mask,weight_decay,sample_weight)
        w,b,v,c=self.weights
        logits=np.asarray((np.maximum(x@w+b,0)*mask)@v+c,dtype=np.float64)
        ce=logsumexp(logits,axis=1)-logits[np.arange(len(y)),y]
        sw=np.ones(len(y),dtype=np.float64) if sample_weight is None else np.asarray(sample_weight,dtype=np.float64)
        loss=float((ce*(sw/sw.sum())).sum())+.5*weight_decay*sum(float((a*a).sum()) for a in self.weights)
        return loss,grads
