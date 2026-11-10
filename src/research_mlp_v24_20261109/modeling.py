"""One-hidden-layer sparse MLP, with explicit parameterized dropout training."""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax,logsumexp

@dataclass
class Network:
    weights:list
    dropout:float
    seed:int

    @classmethod
    def initialize(cls,dim,hidden,dropout,seed):
        if not 0<=dropout<1:raise ValueError('Dropout in [0,1) required')
        rng=np.random.default_rng(seed)
        return cls([(rng.standard_normal((dim,hidden))*.5).astype(np.float32),
                    np.zeros(hidden,np.float32),
                    (rng.standard_normal((hidden,5))*np.sqrt(2/hidden)).astype(np.float32),
                    np.zeros(5,np.float32)],float(dropout),int(seed))

    def hidden(self,x):return np.maximum(x@self.weights[0]+self.weights[1],0)

    def predict_proba(self,x):
        logits=self.hidden(x)@self.weights[2]+self.weights[3]
        return softmax(np.asarray(logits,dtype=np.float64),axis=1)

    def mask_bank(self,draws=64,bank_seed=7151):
        rng=np.random.default_rng(int(bank_seed)+self.seed)
        keep=1-self.dropout
        return (rng.random((int(draws),len(self.weights[1])))>=self.dropout).astype(np.float32)/keep

    def loss_gradient(self,x,y,mask,weight_decay,sample_weight):
        """Global mean-one weighted risk: divide by batch length, never sum(w_batch)."""
        w,b,v,c=self.weights
        sw=np.asarray(sample_weight,dtype=np.float64)
        if sw.shape!=(len(y),) or (sw<0).any() or not np.isfinite(sw).all():raise ValueError('Bad weights')
        pre=x@w+b;h=np.maximum(pre,0);dropped=h*mask
        logits=dropped@v+c
        lp=np.asarray(logits,dtype=np.float64)
        loss=float(np.mean(sw*(logsumexp(lp,axis=1)-lp[np.arange(len(y)),y])))
        loss+=.5*weight_decay*sum(float(np.sum(a.astype(np.float64)**2)) for a in self.weights)
        delta=softmax(logits,axis=1);delta[np.arange(len(y)),y]-=1
        delta*=np.asarray(sw/len(y),dtype=delta.dtype)[:,None]
        dh=(delta@v.T)*mask*(pre>0)
        gradients=[x.T@dh+weight_decay*w,dh.sum(0)+weight_decay*b,
                   dropped.T@delta+weight_decay*v,delta.sum(0)+weight_decay*c]
        return loss,gradients

def entropy(p):
    p=np.asarray(p,np.float64)
    return -np.sum(p*np.log(np.maximum(p,np.finfo(np.float64).tiny)),axis=-1)

def mc_outputs(network,x,draws=64,bank_seed=7151):
    """Cache the deterministic hidden layer; execute all mask/output passes."""
    h=network.hidden(x);bank=network.mask_bank(draws,bank_seed)
    ps=np.asarray([softmax(np.asarray((h*m)@network.weights[2]+network.weights[3],np.float64),axis=1) for m in bank])
    ps/=ps.sum(2,keepdims=True)
    mean=ps.mean(0);mean/=mean.sum(1,keepdims=True)
    pe=entropy(mean);eh=entropy(ps).mean(0)
    if np.min(pe-eh)<-1e-12:raise ArithmeticError('Negative MI beyond roundoff')
    return {'probability':mean,'draws':ps,'mi':np.maximum(pe-eh,0),
            'predictive_entropy':pe,'expected_entropy':eh}

def load_network(path,dropout,seed):
    with np.load(path,allow_pickle=False) as z:
        return Network([z[f'w{i}'].copy() for i in range(4)],float(dropout),int(seed))
