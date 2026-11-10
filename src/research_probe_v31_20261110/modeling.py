"""Weighted fit-only scalar normalization and deterministic multinomial heads."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.special import softmax,logsumexp
from sklearn.linear_model import LogisticRegression


def weighted_rms_stats(x,w,chunk=2048):
    """ONE positive scalar per representation; no rows/features are normalized."""
    w = np.asarray(w,np.float64)
    if x.ndim != 2 or not x.shape[0] or w.shape != (x.shape[0],) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Aligned positive fit weights required')
    square_sum = 0.
    for start in range(0,x.shape[0],chunk):
        batch = x[start:start+chunk].astype(np.float64)
        values = batch.data if sparse.issparse(batch) else batch
        if not np.isfinite(values).all():raise ValueError('Finite features required')
        norms = np.asarray(batch.multiply(batch).sum(axis=1)).ravel() if sparse.issparse(batch) else np.einsum('ij,ij->i',batch,batch)
        square_sum += float(np.dot(w[start:start+len(norms)],norms))
    rms = float(np.sqrt(square_sum/w.sum()))
    if not np.isfinite(rms) or rms <= 0:raise ValueError('Positive nonzero representation RMS required')
    return {'n':len(w),'dimension':int(x.shape[1]),'weighted_squared_norm_sum':square_sum,
            'sum_fit_weights':float(w.sum()),'weighted_mean_row_squared_norm':square_sum/float(w.sum()),
            'rms':rms,'multiplier':1/rms,'fitted_role':'fit','single_scalar':True}


def scaled(x,rms):
    if not np.isfinite(rms) or rms <= 0:raise ValueError('Positive scalar RMS required')
    # Float64 is explicit for BOTH spaces; CSR is never densified or centered.
    return x.astype(np.float64)*(1/float(rms))


def make_estimator(C,*,max_iter=1000,tol=1e-4):
    # sklearn1.9 multinomial is automatic for >2 classes. No deprecated penalty,
    # multi_class or n_jobs flags; no warm start or class-weight multiplication.
    return LogisticRegression(C=float(C),solver='lbfgs',tol=tol,max_iter=max_iter,
        fit_intercept=True,class_weight=None,random_state=0,warm_start=False)


def convergence_eligible(n_iter,warning_categories,max_iter):
    return bool(np.max(n_iter) < max_iter and 'ConvergenceWarning' not in warning_categories)


def selection_key(metric,C):
    return (-metric['macro_f1_full5'],metric['nll'],float(C))


def objective_gradient(coef,intercept,x,y,w,C):
    """Equivalent sklearn lbfgs objective, in mean-N risk units.

    mean(w*CE)+||coef||²/(2*C*N); intercept is UNPENALIZED.
    sklearn internally divides by sum(w), with L2=1/(C*sum(w)).
    """
    y,w = np.asarray(y),np.asarray(w,np.float64)
    if len(y) != x.shape[0] or w.shape != y.shape or (w <= 0).any() or not np.isfinite(w).all() or C <= 0:
        raise ValueError('Invalid objective inputs')
    logits = x@coef.T+intercept
    lp = logits-logsumexp(logits,axis=1,keepdims=True)
    loss = float(-np.sum(w*lp[np.arange(len(y)),y])/len(y)+np.square(coef).sum()/(2*C*len(y)))
    delta = np.exp(lp);delta[np.arange(len(y)),y] -= 1;delta *= (w/len(y))[:,None]
    return loss,np.asarray(x.T@delta).T+coef/(C*len(y)),delta.sum(0)


@dataclass
class LinearProbe:
    coef:np.ndarray
    intercept:np.ndarray

    def predict_proba(self,x):
        if x.shape[1] != self.coef.shape[1]:raise ValueError('Wrong representation width')
        return softmax(np.asarray(x@self.coef.T+self.intercept,np.float64),axis=1)


def load_probe(path):
    with np.load(path,allow_pickle=False) as z:
        if not np.array_equal(z['classes'],np.arange(5)):raise ValueError('Wrong probe class order')
        coef,intercept = z['coef'].copy(),z['intercept'].copy()
    if coef.ndim != 2 or coef.shape[0] != 5 or intercept.shape != (5,) or not np.isfinite(coef).all() or not np.isfinite(intercept).all():
        raise ValueError('Invalid saved multinomial head')
    return LinearProbe(coef,intercept)
