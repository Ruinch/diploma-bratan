"""Matched V11 heads; independent point ensemble is explicitly not a posterior."""
from pathlib import Path
import json
import numpy as np
from src.research_v9_20261103.modeling import Bundle as ParentBundle,load_checked as parent_load,CLASSES,entropy,diagonal_precision
from src.research_v10_20261103.weights import Network as StableNetwork
from src.review_policy_v9_20261103.calibration import temperature_scale64
from .features import Features

class Network(StableNetwork):
    @classmethod
    def paired_initialize(cls,dim,parent_dimension,hidden,dropout,seed):
        if dim<parent_dimension:raise ValueError('Cannot remove parent coordinates')
        base=cls.initialize(parent_dimension,hidden,dropout,seed)
        extra=(np.random.default_rng(seed+110000).standard_normal((dim-parent_dimension,hidden))*.5).astype(np.float32)
        base.weights[0]=np.vstack([base.weights[0],extra])
        return base

class Bundle(ParentBundle):
    def predict_matrix(self,sparse,head='bayesian',seed=17,draws=64,bank_seed=7151):
        if head!='ensemble':
            result=super().predict_matrix(sparse,head,seed,draws,bank_seed)
            result['approximation_kind']=('MC_dropout_approximate_posterior' if head=='bayesian' else
                'diagonal_Laplace_approximate_posterior' if head=='laplace' else 'deterministic_point_prediction')
            return result
        predictions=np.asarray([self.networks[s].predict_proba(sparse) for s in (17,42,73)],dtype=np.float64)
        predictions/=predictions.sum(2,keepdims=True)
        raw=predictions.mean(0);raw/=raw.sum(1,keepdims=True)
        eh=entropy(predictions).mean(0);pe=entropy(raw)
        p=temperature_scale64(raw,self.temperatures.get('ensemble',1.))
        return {'raw_probability':raw,'probability':p,'mutual_information':np.maximum(pe-eh,0),
            'predictive_entropy':pe,'expected_conditional_entropy':eh,'class_order':CLASSES,
            'predicted_label':np.asarray(CLASSES)[p.argmax(1)],'msp_uncertainty':1-p.max(1),'head':head,
            'payload_only':False,'input_unit':'mixed_training_HTTP_inference',
            'approximation_kind':'independent_point_ensemble_not_Bayesian'}

def load_checked(folder):
    # Parent verifies every code/model hash and protocol before opening pickle.
    root=Path(__file__).resolve().parents[2]
    lock=json.loads((Path(folder)/'MODEL_LOCK.json').read_text(encoding='utf8'))
    required={'src/research_v11_20261103/features.py','src/research_v11_20261103/modeling.py',
              'src/research_v10_20261103/weights.py'}
    if not required<=set(lock['source_files']):raise ValueError('V11 dependencies are not bound')
    if lock.get('protocol_path')!='experiments/v11_six_stages_20261103/PROTOCOL.json':raise ValueError('Unexpected V11 protocol')
    result=parent_load(folder)
    if not isinstance(result,Bundle) or not isinstance(result.features,Features):raise ValueError('Not a V11 bundle')
    return result
