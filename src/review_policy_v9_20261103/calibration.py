"""Common float64 probability/calibration metric boundary for a new release.

Old frozen probabilities and fitted temperatures must not be rewritten. This
module provides a new function copy for prospective training/calibration only.
"""
import numpy as np

EPS64=np.finfo(np.float64).eps

def probability64(probability):
    p=np.array(probability,dtype=np.float64,copy=True)
    if p.ndim!=2 or len(p)==0 or p.shape[1]<2 or not np.isfinite(p).all() or (p<0).any():
        raise ValueError('Finite nonnegative N-by-K probability matrix required')
    totals=p.sum(axis=1,keepdims=True)
    if not np.allclose(totals,1.,atol=2e-6,rtol=0):raise ValueError('Probability rows must sum to one')
    return p/totals

def temperature_scale64(probability,temperature):
    if not np.isscalar(temperature) or not np.isfinite(temperature) or temperature<=0:raise ValueError('Positive finite temperature required')
    p=probability64(probability)
    logits=np.log(np.clip(p,EPS64,1.-EPS64))/float(temperature)
    ex=np.exp(logits-logits.max(axis=1,keepdims=True))
    return ex/ex.sum(axis=1,keepdims=True)

def nll64(y,probability):
    p=probability64(probability);target=np.asarray(y)
    if target.shape!=(len(p),) or not np.issubdtype(target.dtype,np.integer) or (target<0).any() or (target>=p.shape[1]).any():
        raise ValueError('Integer class indices, one per probability row, required')
    return float(-np.log(np.clip(p[np.arange(len(p)),target],EPS64,1.-EPS64)).mean())

def fit_temperature64(probability,y,*,role='calibration',bounds=(.05,20.)):
    """Fit only on an explicitly named calibration role; no external-label tuning."""
    if role!='calibration':raise ValueError('Temperature fitting requires calibration role')
    if len(bounds)!=2 or not 0<bounds[0]<bounds[1]:raise ValueError('Positive increasing temperature bounds required')
    from scipy.optimize import minimize_scalar
    p=probability64(probability);baseline=nll64(y,p)
    result=minimize_scalar(lambda logt:nll64(y,temperature_scale64(p,np.exp(logt))),
                           bounds=np.log(np.asarray(bounds,dtype=np.float64)),method='bounded')
    if not result.success:raise ArithmeticError('Temperature minimization failed')
    t=float(np.exp(result.x))
    return {'temperature':t,'nll64_before':baseline,'nll64_after':nll64(y,temperature_scale64(p,t)),
            'role':'calibration','clip_epsilon':float(EPS64),'probability_dtype':'float64'}
