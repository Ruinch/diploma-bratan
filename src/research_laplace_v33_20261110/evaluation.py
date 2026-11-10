"""Matched MAP/MC heads, 24 scalar temperatures, then opened diagnostics."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import role_data,transform_role,banks,reuse_state
from .modeling import predict
from .training import training_state,load_posterior
from src.research_probe_v31_20261110.training import classification,fixed_odds15
from src.research_probe_v31_20261110.evaluation import _v25_role
from src.research_mlp_v24_20261109 import metrics


def predict_all(representation,x,*,primary_Z,secondary_Z=None,store_draws=False):
    model=load_posterior(representation)
    return predict(model['theta'],model['precision_cholesky'],x,primary_Z,secondary_Z,store_draws=store_draws)


def calibrate_all():
    cfg,_=training_state();reuse_state()
    destinations=[RUN/'CALIBRATION_COMPLETE.json']
    for representation in REPRESENTATIONS:destinations.extend(folder(representation)/name for name in ('calibration_predictions.npz','CALIBRATION.json','MODEL_LOCK.json'))
    absent(destinations)
    if (RUN/'EVALUATION_STARTED.json').exists():raise ValueError('No postdiagnostic recalibration')
    raw_x,y,ids,_,binding=role_data('calibration');primary,_=banks();locks={}
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for representation in REPRESENTATIONS:
            x=transform_role(representation,raw_x)
            output,_=predict_all(representation,x,primary_Z=primary,secondary_Z=None,store_draws=False)
            heads={head:metrics.calibrate(output[head+'_raw_p'],y) for head in HEADS}
            directory=folder(representation)
            save_npz(directory/'calibration_predictions.npz',**{head+'_raw_p':output[head+'_raw_p'] for head in HEADS},labels=y,ids=ids)
            write(directory/'CALIBRATION.json',{'schema':'v33-four-head-calibration-1','representation':representation,
                'protocol_sha256':sha(RUN/'PROTOCOL.json'),'training_complete_sha256':sha(RUN/'TRAINING_COMPLETE.json'),
                'binding':binding,'heads':heads,'predictions_sha256':sha(directory/'calibration_predictions.npz'),
                'secondary_bank_calibrated':False,'temperature_after_posterior_probability_mean':True})
            files={name:sha(directory/name) for name in ('FIT_LOCK.json','posterior.npz','train_results.json','CALIBRATION.json','calibration_predictions.npz')}
            write(directory/'MODEL_LOCK.json',{'schema':'v33-final-model-lock-1','representation':representation,
                'protocol_sha256':sha(RUN/'PROTOCOL.json'),'reuse_sha256':sha(RUN/'REUSE.json'),
                'banks_sha256':sha(RUN/'banks.npz'),'files':files,
                'MAP_and_Laplace_share_exact_refined_head':True,'all_six_refinements_before_temperatures':True})
            locks[representation]={'model_lock_sha256':sha(directory/'MODEL_LOCK.json'),'calibration_sha256':sha(directory/'CALIBRATION.json')}
            print('V33_CALIBRATED',representation,flush=True)
    write(RUN/'CALIBRATION_COMPLETE.json',{'schema':'v33-calibration-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'training_complete_sha256':sha(RUN/'TRAINING_COMPLETE.json'),
        'locks':locks,'temperatures':24,'all_six_final_locks_before_opened_diagnostics':True})


def calibration_state():
    cfg,_=training_state();complete=read(RUN/'CALIBRATION_COMPLETE.json')
    if (complete['protocol_sha256']!=sha(RUN/'PROTOCOL.json') or complete['training_complete_sha256']!=sha(RUN/'TRAINING_COMPLETE.json') or
        set(complete['locks'])!=set(REPRESENTATIONS) or complete['temperatures']!=24):raise ValueError('Changed calibration completion')
    temperatures={}
    for representation,item in complete['locks'].items():
        directory=folder(representation)
        if sha(directory/'MODEL_LOCK.json')!=item['model_lock_sha256'] or sha(directory/'CALIBRATION.json')!=item['calibration_sha256']:
            raise ValueError('Changed final calibration/model lock')
        lock=read(directory/'MODEL_LOCK.json')
        if lock['protocol_sha256']!=sha(RUN/'PROTOCOL.json') or lock['reuse_sha256']!=sha(RUN/'REUSE.json') or lock['banks_sha256']!=sha(RUN/'banks.npz'):
            raise ValueError('Final model binding changed')
        for name,digest in lock['files'].items():
            if sha(directory/name)!=digest:raise ValueError('Changed frozen posterior artifact')
        temperatures[representation]={head:v['temperature'] for head,v in read(directory/'CALIBRATION.json')['heads'].items()}
    return cfg,complete,temperatures


def head_report(y,arrays,temperatures,ids):
    output={}
    for head in HEADS:
        raw=arrays[head+'_raw_p'];p=metrics.temperature(raw,temperatures[head]);decision=fixed_odds15(raw)
        arrays[head+'_p']=p;arrays[head+'_fixed_odds15_scores']=decision
        item={'raw':metrics.basic(y,raw),'calibrated':metrics.basic(y,p),'fixed_odds15':classification(y,decision),
            'review80_MSP':metrics.review(y,raw,1-raw.max(1),ids),
            'review80_fixed_MSP':metrics.review(y,decision,1-raw.max(1),ids),
            'fixed_policy_scores_are_calibrated_probabilities':False}
        if head!='map':
            item.update(review80_MI=metrics.review(y,raw,arrays[head+'_mi'],ids),
                review80_fixed_MI=metrics.review(y,decision,arrays[head+'_mi'],ids))
        output[head]=item
    secondary=arrays['secondary64_raw_p'];decision=fixed_odds15(secondary)
    output['secondary64']={'raw':metrics.basic(y,secondary),'fixed_odds15':classification(y,decision),
        'review80_MI':metrics.review(y,secondary,arrays['secondary64_mi'],ids),
        'review80_MSP':metrics.review(y,secondary,1-secondary.max(1),ids),
        'review80_fixed_MI':metrics.review(y,decision,arrays['secondary64_mi'],ids),
        'review80_fixed_MSP':metrics.review(y,decision,1-secondary.max(1),ids),
        'secondary_bank_used_for_selection_or_calibration':False}
    return output


def evaluate_all(include_v25=True):
    cfg,_,temperatures=calibration_state();primary,secondary=banks()
    roles=('internal','external','v25_opened') if include_v25 else ('internal','external')
    directory=physical(RUN/'evaluation');destinations=[RUN/'EVALUATION_STARTED.json',RUN/'EVALUATION_COMPLETE.json']
    for role in roles:
        for representation in REPRESENTATIONS:destinations.extend(directory/f'{role}_{representation}.{ext}' for ext in ('npz','json'))
    absent(destinations)
    write(RUN/'EVALUATION_STARTED.json',{'created_utc':now(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),
        'calibration_complete_sha256':sha(RUN/'CALIBRATION_COMPLETE.json'),'roles':roles,'new_closed_test':False,
        'primary_head':'mc64','primary_representation':'hidden_dropout_seed17','no_postdiagnostic_model_selection':True})
    files,bindings={},{}
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for role in roles:
            raw_x,y,ids,groups,binding=_v25_role() if role=='v25_opened' else role_data(role)
            bindings[role]=binding
            for representation in REPRESENTATIONS:
                began=time.perf_counter();x=transform_role(representation,raw_x);representation_seconds=time.perf_counter()-began
                began=time.perf_counter();arrays,times=predict_all(representation,x,primary_Z=primary,secondary_Z=secondary,store_draws=True)
                posterior_seconds=time.perf_counter()-began
                heads=head_report(y,arrays,temperatures[representation],ids);arrays.update(labels=y,ids=ids,groups=groups)
                stem=f'{role}_{representation}'
                save_npz(directory/(stem+'.npz'),**arrays)
                write(directory/(stem+'.json'),{'schema':'v33-opened-posterior-diagnostic-1','role':role,'representation':representation,
                    'heads':heads,'binding':binding,'new_closed_test':False,'primary_model_changed':False,
                    'posterior_scope':'generalized weighted head-only pseudo posterior; fixed encoder uncertainty omitted',
                    'MI_and_MSP_use_same_head_predictions':True,'primary64_draws_stored':True,
                    'all_primary_budgets_use_nested_same_weight_bank':True,'same_weight_draw_shared_across_requests':True,
                    'secondary64_bank_is_raw_stability_diagnostic_only':True,
                    'inference_cost':{'n':len(y),'representation_seconds':representation_seconds,
                        'posterior_all_budgets_wall_seconds':posterior_seconds,**times,
                        'separate_forward_pass_per_draw_budget':True,
                        'probability_times_exclude_moment_computation':True,'moment_times_saved_separately':True,
                        'total_prediction_times_include_probability_entropy_MI_and_optional64_draw_array_writes':True,
                        'total_times_exclude_calibration_metrics_disk_storage_and_initial_HTTP_feature_extraction':True,
                        'scope':'single offline batch from cached raw CSR; includes encoder/binding work, excludes initial HTTP feature extraction',
                        'server_latency_or_p95':False}})
                for ext in ('npz','json'):
                    path=directory/(stem+'.'+ext);files[relative(path)]=sha(path)
                print('V33_EVALUATED',role,representation,flush=True)
    calibration_state()
    write(RUN/'EVALUATION_COMPLETE.json',{'schema':'v33-evaluation-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'calibration_complete_sha256':sha(RUN/'CALIBRATION_COMPLETE.json'),
        'files':files,'roles':bindings,'new_closed_test':False,'primary_model_changed':False,
        'model_or_thresholds_changed_after_evaluation':False})
