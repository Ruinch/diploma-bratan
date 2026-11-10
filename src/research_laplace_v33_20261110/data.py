"""Reference fixed V31 encoders, old weights and once-scaled H; no new data."""
import numpy as np
from .common import *
from .modeling import reference_theta
from src.research_probe_v31_20261110 import data as parent_data
from src.research_probe_v31_20261110.modeling import load_probe
from src.research_probe_v31_20261110.data import role_data,input_text,transform_role


def parent_head(representation):
    if representation not in REPRESENTATIONS:raise ValueError('Unregistered fixed encoder')
    directory=V31_MODEL/representation;selected=read(directory/'SELECTED.json')
    lock=read(directory/'MODEL_LOCK.json')
    for name,digest in lock['files'].items():
        if sha(physical(ROOT/name))!=digest:raise ValueError('Changed V31 head binding')
    path=physical(ROOT/selected['head_path'])
    if sha(path)!=selected['head_sha256']:raise ValueError('Changed initial V31 head')
    net=load_probe(path)
    return reference_theta(net.coef,net.intercept),float(selected['C']),path


def prepare():
    absent([RUN/'REUSE.json',RUN/'banks.npz'])
    validate_config(read(RUN/'PROTOCOL.json'))
    from src.research_probe_v31_20261110.evaluation import calibration_state as parent_state
    parent_state()
    parent=parent_data.reuse_state();reps={}
    for representation in REPRESENTATIONS:
        theta,C,path=parent_head(representation)
        if theta.shape!=(4,65):raise ValueError('Expected 260 identifiable parameters')
        entry=parent['representations'][representation]
        reps[representation]={'C':C,'initial_head_path':relative(path),'initial_head_sha256':sha(path),
            'initial_reference_theta_digest':weight_digest([theta]),'RMS':entry['RMS'],
            'activations':entry['activations'],'encoder':entry['encoder'],
            'parent_selected_sha256':sha(V31_MODEL/representation/'SELECTED.json'),
            'parent_model_lock_sha256':sha(V31_MODEL/representation/'MODEL_LOCK.json')}
    primary=np.random.default_rng(POSTERIOR['bank_seed']).standard_normal((256,260))
    secondary=np.random.default_rng(POSTERIOR['secondary_bank_seed']).standard_normal((64,260))
    save_npz(RUN/'banks.npz',primary_Z=primary,secondary_Z=secondary)
    write(RUN/'REUSE.json',{'schema':'v33-fixed-head-reuse-1','created_utc':now(),
        'parent_protocol_sha256':sha(V31_RUN/'PROTOCOL.json'),'parent_reuse_sha256':sha(V31_RUN/'REUSE.json'),
        'parent_calibration_complete_sha256':sha(V31_RUN/'CALIBRATION_COMPLETE.json'),
        'fit_arrays_path':parent['fit_arrays_path'],'fit_arrays_sha256':parent['fit_arrays_sha256'],
        'feature_reference_path':parent['feature_reference_path'],'feature_reference_sha256':parent['feature_reference_sha256'],
        'representations':reps,'fit_n':99480,'new_fit_rows':0,'V32_rows_used':0,
        'RMS_applied_exactly_once_by_parent_data_loader':True,'new_hidden_cache_created':False,
        'banks_path':relative(RUN/'banks.npz'),'banks_sha256':sha(RUN/'banks.npz'),
        'no_model_fit_or_test_prediction_in_prepare':True,'environment':environment(),
        'posterior_kind':'generalized weighted pseudo posterior; fixed-encoder uncertainty omitted'})


def reuse_state():
    reuse=read(RUN/'REUSE.json')
    for field,name in (('parent_protocol_sha256','PROTOCOL.json'),('parent_reuse_sha256','REUSE.json'),
        ('parent_calibration_complete_sha256','CALIBRATION_COMPLETE.json')):
        if sha(V31_RUN/name)!=reuse[field]:raise ValueError('Changed V31 binding')
    for name,key in (('fit_arrays_path','fit_arrays_sha256'),('banks_path','banks_sha256')):
        if sha(physical(ROOT/reuse[name]))!=reuse[key]:raise ValueError('Changed fit/bank input')
    return reuse


def training_data(representation):
    reuse=reuse_state();theta,C,path=parent_head(representation);entry=reuse['representations'][representation]
    if entry['C']!=C or sha(path)!=entry['initial_head_sha256'] or weight_digest([theta])!=entry['initial_reference_theta_digest']:
        raise ValueError('Changed prospective initialization')
    x,y,w,ids=parent_data.training_data(representation)
    if x.shape!=(99480,64) or len(y)!=99480:raise ValueError('Wrong old fit scope')
    return x,y,w,ids,theta,C


def banks():
    reuse=reuse_state()
    with np.load(ROOT/reuse['banks_path'],allow_pickle=False) as z:a,b=z['primary_Z'].copy(),z['secondary_Z'].copy()
    if a.shape!=(256,260) or b.shape!=(64,260) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Wrong frozen banks')
    return a,b
