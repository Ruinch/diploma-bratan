"""Primary metrics and fixed-budget review; independently audited in audit/review."""
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
from sklearn.metrics import confusion_matrix,precision_recall_fscore_support,roc_auc_score
from .common import CLASSES
EPS=np.finfo(np.float64).eps

def probability(p):
    p=np.asarray(p,np.float64)
    if p.ndim!=2 or p.shape[1]!=5 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=2e-6,rtol=0):raise ValueError('Invalid simplex')
    return p/p.sum(1,keepdims=True)

def temperature(p,t):
    if not np.isfinite(t) or t<=0:raise ValueError('Positive temperature required')
    return softmax(np.log(np.clip(probability(p),EPS,1-EPS))/float(t),axis=1)

def nll(y,p):
    p=probability(p)
    return float(-np.log(np.clip(p[np.arange(len(y)),y],EPS,1-EPS)).mean())

def calibrate(p,y):
    result=minimize_scalar(lambda lt:nll(y,temperature(p,np.exp(lt))),bounds=np.log([.05,20.]),method='bounded',options={'xatol':1e-8})
    if not result.success:raise ArithmeticError('Temperature fit failed')
    t=float(np.exp(result.x))
    # Including identity is predeclared, so calibration cannot worsen its own NLL.
    if nll(y,p)<=nll(y,temperature(p,t)):t=1.
    return {'temperature':t,'role':'calibration','n':len(y),'nll_before':nll(y,p),'nll_after':nll(y,temperature(p,t)),'bounds':[.05,20.],'identity_candidate':True}

def basic(y,p):
    p=probability(p);y=np.asarray(y,dtype=int);pred=p.argmax(1);n=len(y)
    cm=confusion_matrix(y,pred,labels=range(5))
    prec,rec,f1,support=precision_recall_fscore_support(y,pred,labels=range(5),zero_division=0)
    conf=p.max(1);correct=pred==y;bins=np.minimum((conf*15).astype(int),14)
    rel=[];ece=0.
    for k in range(15):
        ix=bins==k;count=int(ix.sum())
        acc=float(correct[ix].mean()) if count else None;mean=float(conf[ix].mean()) if count else None
        if count:ece+=count/n*abs(acc-mean)
        rel.append({'bin':k,'count':count,'accuracy':acc,'confidence':mean})
    a=y!=0;b=y==0;fn=int((a&(pred==0)).sum());fa=int((b&(pred!=0)).sum())
    return {'n':n,'accuracy':float(correct.mean()),'confusion':cm.tolist(),
            'macro_f1_full5':float(f1.mean()),'macro_f1_supported':float(f1[support>0].mean()),
            'nll':nll(y,p),'brier':float(np.sum((p-np.eye(5)[y])**2,axis=1).mean()),'ece15':float(ece),
            'clipped_true_probability_rows':int((p[np.arange(n),y]<EPS).sum()),'reliability':rel,
            'attack_misses':{'count':fn,'total':int(a.sum()),'rate':float(fn/a.sum()) if a.any() else None},
            'false_alarms':{'count':fa,'total':int(b.sum()),'rate':float(fa/b.sum()) if b.any() else None},
            'per_class':[{'label':CLASSES[i],'support':int(support[i]),'predicted_n':int(cm[:,i].sum()),'tp':int(cm[i,i]),'precision':float(prec[i]),'recall':float(rec[i]),'f1':float(f1[i])} for i in range(5)]}

def review(y,p,score,ids):
    y=np.asarray(y);p=probability(p);score=np.asarray(score,np.float64);ids=np.asarray(ids)
    if not np.isfinite(score).all() or len(set(ids.tolist()))!=len(y):raise ValueError('Finite scores and unique tie IDs required')
    nr=int(np.floor(.2*len(y)));na=len(y)-nr;ix=np.lexsort((ids,score))[:na]
    error=p.argmax(1)!=y;errors=int(error[ix].sum())
    return {'accepted_count':na,'reviewed_count':nr,'total':len(y),'errors':errors,'accepted_risk':errors/na,
            'error_auroc':float(roc_auc_score(error,score)) if len(np.unique(error))==2 else None,
            'reviewed_errors':int(error.sum())-errors,'actual_coverage':na/len(y),
            'accepted_attack_misses':int(((y[ix]!=0)&(p[ix].argmax(1)==0)).sum()),
            'accepted_false_alarms':int(((y[ix]==0)&(p[ix].argmax(1)!=0)).sum())}
