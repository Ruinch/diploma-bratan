"""V9 weighted MLP and float64 output boundary, derived from frozen V8.

Inherited MC dropout and Laplace approximations retain their stated limitations.
The new representation and weighted fit do not establish Bayesian superiority.
"""
import hashlib,json,pickle
from pathlib import Path
import numpy as np
from scipy.special import softmax

from src.research_v8_20261103.modeling import (Network as V8Network,Bundle as V8Bundle,entropy)
from src.review_policy_v9_20261103.calibration import temperature_scale64
from .features import Features

CLASSES=('normal','sqli','xss','command_injection','path_traversal')

def _sample_weights(sample_weight,n):
    weight=np.asarray(sample_weight,dtype=np.float64)
    with np.errstate(over='ignore',invalid='ignore'):total=weight.sum()
    if weight.shape!=(n,) or not np.isfinite(weight).all() or (weight<0).any() or not np.isfinite(total) or total<=0:
        raise ValueError('sample_weight must be finite nonnegative N-vector with positive sum')
    return weight

class Network(V8Network):
    """Same architecture/MC inference; optional weighted-mean NLL gradients."""
    def loss_gradient(self,x,y,mask,weight_decay,sample_weight=None):
        if sample_weight is None:return super().loss_gradient(x,y,mask,weight_decay)
        sw=_sample_weights(sample_weight,len(y));w,b,v,c=self.weights
        pre=x@w+b;h=np.maximum(pre,0);dropped=h*mask;p=softmax(dropped@v+c,axis=1)
        normalized=sw/sw.sum()
        loss=float(np.sum(normalized*(-np.log(np.maximum(p[np.arange(len(y)),y].astype(np.float64),1e-30)))))
        loss+=.5*weight_decay*sum(float((a*a).sum()) for a in self.weights)
        delta=p.copy();delta[np.arange(len(y)),y]-=1
        delta*=np.asarray(normalized,dtype=delta.dtype)[:,None]
        dh=(delta@v.T)*mask*(pre>0)
        return loss,[x.T@dh+weight_decay*w,dh.sum(axis=0)+weight_decay*b,
                     dropped.T@delta+weight_decay*v,delta.sum(axis=0)+weight_decay*c]

def diagonal_precision(x,probability,C,sample_weight=None):
    """Fit-only diagonal weighted softmax curvature; independent-coordinate approximation."""
    p=np.asarray(probability,dtype=np.float64)
    if p.ndim!=2 or p.shape[0]!=x.shape[0] or p.shape[1]!=len(CLASSES) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1,atol=2e-6):
        raise ValueError('Probability matrix must have N rows and5 canonical classes')
    if not np.isfinite(C) or C<=0:raise ValueError('Positive finite C required')
    sw=np.ones(x.shape[0]) if sample_weight is None else _sample_weights(sample_weight,x.shape[0])
    curvature=p*(1-p)*sw[:,None]
    weights=np.asarray(x.multiply(x).astype(np.float64).T@curvature).T+1/float(C)
    bias=curvature.sum(axis=0)
    if not np.isfinite(weights).all() or not np.isfinite(bias).all() or (weights<=0).any() or (bias<=0).any():
        raise ArithmeticError('Nonpositive/nonfinite weighted Laplace precision')
    return weights,bias

class Bundle(V8Bundle):
    """V8 task interface, field-focused matrix, unchanged raw MI, float64 calibration."""
    def predict_matrix(self,sparse,head='bayesian',seed=17,draws=64,bank_seed=7151):
        result=super().predict_matrix(sparse,head,seed,draws,bank_seed)
        key=head if head in ('strong','sparse','laplace') else f'{head}_{seed}'
        raw=np.asarray(result['raw_probability'],dtype=np.float64)
        p=temperature_scale64(raw,self.temperatures.get(key,1.))
        result.update(raw_probability=raw,probability=p,predicted_label=np.asarray(CLASSES)[p.argmax(1)],
                      msp_uncertainty=1-p.max(1),payload_only=False,
                      input_unit='mixed_training_HTTP_inference')
        return result

def load_checked(folder):
    """Load a locally produced V9 bundle only after protocol/code/model hash checks."""
    root=Path(__file__).resolve().parents[2];original=Path(folder).absolute()
    if original.is_symlink() or original.is_junction():raise ValueError('Model directory must be physical')
    folder=original.resolve(strict=True)
    if not folder.is_relative_to(root/'models'):raise ValueError('Only locally produced project models allowed')
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    lock=json.loads((folder/'MODEL_LOCK.json').read_text(encoding='utf8'))
    files=lock['files']
    if not isinstance(files,dict) or 'bundle.pkl' not in files:raise ValueError('MODEL_LOCK must bind bundle.pkl')
    # Validate auxiliary artifacts too: a caller may open ablations.pkl only
    # after this gate returns. No pickle is opened before the full lock passes.
    for name,digest in files.items():
        original_file=folder/name
        checked=original_file.resolve(strict=True)
        if original_file.is_symlink() or not checked.is_relative_to(folder) or not checked.is_file() or sha(checked)!=digest:
            raise ValueError('Locked model artifact differs: '+name)
    sources={name.replace('\\','/'):digest for name,digest in lock['source_files'].items()}
    required={'src/research_v9_20261103/features.py','src/research_v9_20261103/modeling.py',
              'src/research_v8_20261103/modeling.py','src/review_policy_v9_20261103/calibration.py'}
    if not required<=set(sources):raise ValueError('Model lock must bind V9 and inherited/calibration dependencies')
    for name,digest in sources.items():
        p=(root/name).resolve(strict=True)
        if not p.is_relative_to(root) or sha(p)!=digest:raise ValueError('Locked source differs: '+name)
    protocol_name=lock.get('protocol_path',f'experiments/{folder.name}/PROTOCOL.json')
    protocol_path=(root/protocol_name).resolve(strict=True)
    if not protocol_path.is_relative_to(root/'experiments') or sha(protocol_path)!=lock['protocol_sha256']:
        raise ValueError('Protocol differs from MODEL_LOCK')
    with (folder/'bundle.pkl').open('rb') as f:bundle=pickle.load(f)
    if not isinstance(bundle,Bundle) or bundle.metadata.get('protocol_sha256')!=lock['protocol_sha256']:
        raise ValueError('Wrong local bundle class/protocol binding')
    return bundle
