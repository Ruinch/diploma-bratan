"""Seven calibration temperatures and model locks precede all opened tests."""
import json
import time
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .data import role_data,input_text,transform_role,reuse_state
from .training import training_state,classification,fixed_odds15
from .modeling import load_probe
from src.research_mlp_v24_20261109 import metrics


def selected_probe(representation):
    selected = read(representation_folder(representation)/'SELECTED.json')
    path = physical(ROOT/selected['head_path'])
    if sha(path) != selected['head_sha256']:raise ValueError('Selected linear head changed')
    return load_probe(path)


def calibrate_all():
    cfg,_ = training_state()
    destinations = [RUN/'CALIBRATION_COMPLETE.json']
    for representation in REPRESENTATIONS:destinations.extend(representation_folder(representation)/name for name in ('CALIBRATION.json','calibration_predictions.npz','MODEL_LOCK.json'))
    absent(destinations)
    if (RUN/'EVALUATION_STARTED.json').exists():raise ValueError('No calibration after opened diagnostics')
    raw_x,y,ids,_,binding = role_data('calibration');locks = {}
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for representation in REPRESENTATIONS:
            folder = representation_folder(representation);x = transform_role(representation,raw_x)
            p = selected_probe(representation).predict_proba(x);cal = metrics.calibrate(p,y)
            save_npz(folder/'calibration_predictions.npz',raw_p=p,labels=y,ids=ids)
            write(folder/'CALIBRATION.json',{'schema':'v31-probe-calibration-1','representation':representation,
                'protocol_sha256':sha(RUN/'PROTOCOL.json'),'training_complete_sha256':sha(RUN/'TRAINING_COMPLETE.json'),
                'binding':binding,'calibration':cal,'fixed_policy_scores_calibrated':False,
                'predictions_sha256':sha(folder/'calibration_predictions.npz')})
            selected = read(folder/'SELECTED.json');candidate = candidate_folder(representation,selected['C'])
            files = {relative(folder/name):sha(folder/name) for name in ('SELECTED.json','CALIBRATION.json','calibration_predictions.npz')}
            files.update({relative(candidate/name):sha(candidate/name) for name in ('head.npz','train_results.json','SELECTION.json','selection_predictions.npz')})
            write(folder/'MODEL_LOCK.json',{'schema':'v31-probe-lock-1','representation':representation,
                'protocol_sha256':sha(RUN/'PROTOCOL.json'),'reuse_sha256':sha(RUN/'REUSE.json'),
                'files':files,'all_21_fits_before_selection':True,'all_7_selections_before_calibration':True,
                'deterministic_linear_probe':True,'Bayesian_or_MI_model':False})
            locks[representation] = {'model_lock_sha256':sha(folder/'MODEL_LOCK.json'),'calibration_sha256':sha(folder/'CALIBRATION.json')}
            print('V31_CALIBRATED',representation,flush=True)
    write(RUN/'CALIBRATION_COMPLETE.json',{'schema':'v31-calibration-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'training_complete_sha256':sha(RUN/'TRAINING_COMPLETE.json'),
        'locks':locks,'all_7_model_locks_before_opened_diagnostics':True})


def calibration_state():
    cfg,_ = training_state();complete = read(RUN/'CALIBRATION_COMPLETE.json')
    if (complete['protocol_sha256'] != sha(RUN/'PROTOCOL.json') or
        complete['training_complete_sha256'] != sha(RUN/'TRAINING_COMPLETE.json') or set(complete['locks']) != set(REPRESENTATIONS)):
        raise ValueError('Changed calibration completion')
    temperatures = {}
    for representation,item in complete['locks'].items():
        folder = representation_folder(representation)
        if sha(folder/'MODEL_LOCK.json') != item['model_lock_sha256'] or sha(folder/'CALIBRATION.json') != item['calibration_sha256']:
            raise ValueError('Changed model/calibration lock')
        lock = read(folder/'MODEL_LOCK.json')
        if lock['protocol_sha256'] != sha(RUN/'PROTOCOL.json') or lock['reuse_sha256'] != sha(RUN/'REUSE.json'):raise ValueError('Wrong locked protocol')
        for name,digest in lock['files'].items():
            if sha(physical(ROOT/name)) != digest:raise ValueError('Changed locked probe artifact')
        temperatures[representation] = read(folder/'CALIBRATION.json')['calibration']['temperature']
    return cfg,complete,temperatures


def _v25_role():
    """Previously opened, source-intent V25; quarantine never enters scoring."""
    directory = ROOT/'data/releases/external_eval_v25_20261109/r1';manifest = read(directory/'MANIFEST.json')
    for name in ('inputs.jsonl','labels.jsonl','units.jsonl'):
        if sha(directory/name) != manifest['files'][name]:raise ValueError('V25 release changed')
    def rows(name):
        with (directory/name).open(encoding='utf-8',newline='') as handle:return [json.loads(line) for line in handle if line.strip()]
    inputs,labels,units = [rows(name) for name in ('inputs.jsonl','labels.jsonl','units.jsonl')]
    by_id = {r['id']:r for r in inputs};unit_by_id = {r['id']:r for r in units}
    scored = [r for r in labels if r['label'] is not None];keys = [r['id'] for r in scored]
    if len(keys) != 43 or len(set(keys)) != 43:raise ValueError('Wrong scored V25 identities')
    reuse = reuse_state();ref = physical(ROOT/reuse['feature_reference_path'])
    if sha(ref) != reuse['feature_reference_sha256']:raise ValueError('Changed frozen feature transform')
    output = joblib.load(ref)['features'].transform([input_text(by_id[k]) for k in keys])
    x = output[0] if isinstance(output,tuple) else output
    y = np.asarray([CLASSES.index(r['label']) for r in scored],np.int64)
    _,groups = np.unique([unit_by_id[k]['dependency_component'] for k in keys],return_inverse=True)
    return x,y,np.asarray(keys),groups,{'role':'v25_opened','rows':43,'manifest_sha256':sha(directory/'MANIFEST.json'),
        'labels_are_source_intent':True,'new_closed_test':False,'previously_opened':True}


def evaluate_all(include_v25=True):
    cfg,complete,temperatures = calibration_state()
    roles = ('internal','external','v25_opened') if include_v25 else ('internal','external')
    directory = physical(RUN/'evaluation')
    destinations = [RUN/'EVALUATION_STARTED.json',RUN/'EVALUATION_COMPLETE.json']
    for role in roles:
        for representation in REPRESENTATIONS:destinations.extend(directory/f'{role}_{representation}.{ext}' for ext in ('npz','json'))
    absent(destinations)
    write(RUN/'EVALUATION_STARTED.json',{'created_utc':now(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),
        'calibration_complete_sha256':sha(RUN/'CALIBRATION_COMPLETE.json'),'roles':roles,'new_closed_test':False,
        'all_7_models_locked':True,'no_model_or_C_selection_from_opened_diagnostics':True})
    files,bindings = {},{}
    with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
        for role in roles:
            raw_x,y,ids,groups,binding = _v25_role() if role == 'v25_opened' else role_data(role)
            bindings[role] = binding
            for representation in REPRESENTATIONS:
                began = time.perf_counter();x = transform_role(representation,raw_x)
                representation_seconds = time.perf_counter()-began
                probe = selected_probe(representation)
                began = time.perf_counter();raw = probe.predict_proba(x)
                probability_seconds = time.perf_counter()-began
                p = metrics.temperature(raw,temperatures[representation]);decision = fixed_odds15(raw)
                stem = f'{role}_{representation}'
                save_npz(directory/(stem+'.npz'),raw_p=raw,p=p,fixed_odds15_scores=decision,labels=y,ids=ids,groups=groups)
                write(directory/(stem+'.json'),{'schema':'v31-opened-probe-diagnostic-1','role':role,
                    'representation':representation,'new_closed_test':False,'binding':binding,
                    'raw':metrics.basic(y,raw),'calibrated':metrics.basic(y,p),'fixed_odds15':classification(y,decision),
                    'review80_MSP':metrics.review(y,raw,1-raw.max(1),ids),
                    'review80_fixed_MSP':metrics.review(y,decision,1-raw.max(1),ids),
                    'fixed_policy_scores_are_calibrated_probabilities':False,
                    'deterministic_linear_probe':True,'Bayesian_uncertainty_evaluated':False,
                    'inference_cost':{'n':len(y),'representation_seconds':representation_seconds,
                        'head_probability_seconds':probability_seconds,
                        'total_measured_seconds':representation_seconds+probability_seconds,
                        'scope':'single offline batch diagnostic from existing cached raw CSR',
                        'includes_representation_binding_checks_and_encoder_loading':True,
                        'includes_hidden_encoder_forward':representation != 'raw',
                        'excludes_initial_method_url_body_feature_extraction':True,
                        'excludes_linear_head_loading_and_hash_check':True,
                        'server_latency_or_p95':False,'repeated_benchmark':False}})
                for extension in ('npz','json'):
                    path = directory/(stem+'.'+extension);files[relative(path)] = sha(path)
                print('V31_EVALUATED',role,representation,flush=True)
    calibration_state()
    write(RUN/'EVALUATION_COMPLETE.json',{'schema':'v31-opened-evaluation-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'calibration_complete_sha256':sha(RUN/'CALIBRATION_COMPLETE.json'),
        'files':files,'roles':bindings,'new_closed_test':False,'primary_switch':False,
        'model_or_thresholds_changed_after_evaluation':False})
