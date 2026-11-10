"""Six numerical MAP refinements and posterior locks; no model/C selection."""
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import training_data,reuse_state
from .modeling import design,refine,NumericalFailure


def fit(representation):
    cfg=check_protocol();directory=folder(representation)
    absent([directory/name for name in ('TRAINING_STARTED.json','FIT_FAILED.json','posterior.npz','train_results.json','FIT_LOCK.json')])
    if (RUN/'TRAINING_COMPLETE.json').exists() or (RUN/'CALIBRATION_COMPLETE.json').exists():raise ValueError('Fit stage finished')
    x,y,w,_,theta,C=training_data(representation)
    write(directory/'TRAINING_STARTED.json',{'created_utc':now(),'representation':representation,
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'reuse_sha256':sha(RUN/'REUSE.json'),
        'C':C,'initial_theta_digest':weight_digest([theta]),'N':len(y),'weighted_likelihood':'SUM',
        'new_fit_rows':0,'MAP_and_Laplace_share_refined_head':True})
    try:
        with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
            result=refine(theta,design(x),y,w,C,cfg['training'])
    except NumericalFailure as error:
        write(directory/'FIT_FAILED.json',{'created_utc':now(),'representation':representation,
            'protocol_sha256':sha(RUN/'PROTOCOL.json'),'reason':str(error),'trace':error.trace,
            'old_head_fallback':False,'jitter_added':False,'fit_admitted':False})
        raise
    save_npz(directory/'posterior.npz',**{k:result[k] for k in ('theta','precision','precision_cholesky','covariance')},C=np.asarray(C))
    write(directory/'train_results.json',{'schema':'v33-refined-MAP-posterior-1','created_utc':now(),
        'representation':representation,'protocol_sha256':sha(RUN/'PROTOCOL.json'),'C':C,
        'reuse_sha256':sha(RUN/'REUSE.json'),'posterior_sha256':sha(directory/'posterior.npz'),
        'fit_n':len(y),'sum_fit_weights':float(w.sum()),'theta_dimension':260,
        'initial_theta_digest':weight_digest([theta]),'final_theta_digest':weight_digest([result['theta']]),
        'MAP_and_Laplace_share_exact_head':True,'uncertainty_scope':'head only; generalized weighted pseudo posterior',
        'trace':result['trace'],'accepted_steps':result['accepted_steps'],'objective':result['objective'],
        'gradient_max_abs':result['gradient_max_abs'],'covariance_inverse_residual_inf':result['covariance_inverse_residual_inf'],
        'final_newton_decrement_half':result['trace'][-1]['newton_decrement_half'],
        'worker_seconds':result['seconds'],'prior_intercept_flat':True,'jitter_added':False,
        'selection_or_diagnostic_predictions_performed':False,'new_fit_rows':0,'V32_rows_used':0})
    write(directory/'FIT_LOCK.json',{'schema':'v33-fit-lock-1','representation':representation,
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'files':{name:sha(directory/name) for name in ('posterior.npz','train_results.json')},
        'posterior_covariance_frozen_before_calibration':True})
    print('V33_FIT_COMPLETE',representation,result['accepted_steps'],result['gradient_max_abs'],flush=True)


def _records():
    output={}
    for representation in REPRESENTATIONS:
        directory=folder(representation);lock=read(directory/'FIT_LOCK.json')
        if lock['protocol_sha256']!=sha(RUN/'PROTOCOL.json'):raise ValueError('Wrong posterior lock protocol')
        for name,digest in lock['files'].items():
            if sha(directory/name)!=digest:raise ValueError('Changed numerical MAP/posterior')
        result=read(directory/'train_results.json')
        if result['selection_or_diagnostic_predictions_performed'] or result['fit_n']!=99480 or not result['MAP_and_Laplace_share_exact_head']:
            raise ValueError('Unexpected refinement scope')
        output[representation]={'fit_lock_sha256':sha(directory/'FIT_LOCK.json'),'posterior_sha256':sha(directory/'posterior.npz'),
            'train_results_sha256':sha(directory/'train_results.json')}
    return output


def complete_training():
    check_protocol();reuse_state();absent([RUN/'TRAINING_COMPLETE.json'])
    records=_records()
    write(RUN/'TRAINING_COMPLETE.json',{'schema':'v33-training-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'representations':records,'numerical_MAP_refinements':6,
        'all_6_MAP_and_posterior_locks_before_24_temperatures':True,'new_fit_rows':0})


def training_state():
    cfg=check_protocol();receipt=read(RUN/'TRAINING_COMPLETE.json')
    if receipt['protocol_sha256']!=sha(RUN/'PROTOCOL.json') or receipt['representations']!=_records():raise ValueError('Changed completed fit stage')
    return cfg,receipt


def load_posterior(representation):
    directory=folder(representation);lock=read(directory/'FIT_LOCK.json')
    if sha(directory/'posterior.npz')!=lock['files']['posterior.npz']:raise ValueError('Changed saved posterior')
    with np.load(directory/'posterior.npz',allow_pickle=False) as z:
        return {k:z[k].copy() for k in ('theta','precision','precision_cholesky','covariance','C')}
