"""Read-only V17 control reuse. Never invoke historical preparation or admission."""
import json
import numpy as np
from .common import *
from src.research_v17_20261104.common import base_fit,records,prior
from src.research_v17_20261104.cache import load as load_cache

ROLES=('fit','selection','calibration','internal','external')

def matrix(role,verify=False):
    if role not in ROLES:raise ValueError(role)
    return load_cache(PARENT/'cache'/role/'prefix',verify=verify)

def role_data(role):
    rows=base_fit()[0] if role=='fit' else records(role)
    index=read(PARENT/'cache'/role/'INDEX.json')
    _,y=prior.arrays(rows)
    if index['ids']!=[r['id'] for r in rows] or index['labels']!=y.tolist():raise ValueError('Role row/label mismatch '+role)
    return rows,y

def effective_weights(rows,base):
    base=np.asarray(base,np.float64)
    q=np.zeros(len(rows),np.float64)
    for label in ('normal','sqli','command_injection','path_traversal'):
        ix=np.array([r['label']==label for r in rows])
        q[ix]=base[ix]/base[ix].sum()/4
    weights=.95*base+.05*base.sum()*q
    if not np.isclose(q.sum(),1) or not np.isclose(weights.mean(),1):raise ValueError('Weight normalizer mismatch')
    return weights

def prepare():
    """Verify all read-only caches and persist small aligned fit arrays, before freeze."""
    import joblib
    from src.research_v17_20261104.modeling import load_checked
    if (RUN/'REUSE.json').exists():raise FileExistsError('Reuse receipt already exists')
    rows,wb=base_fit();_,y=prior.arrays(rows)
    ww=effective_weights(rows,wb)
    role_info={}
    for role in ROLES:
        rr,yy=role_data(role);x=matrix(role,verify=True)
        index=read(PARENT/'cache'/role/'INDEX.json')
        if x.shape!=(len(rr),56798):raise ValueError('Feature shape')
        role_info[role]={'n':len(rr),'class_counts':dict(zip(CLASSES,np.bincount(yy,minlength=5).tolist())),
            'index_sha256':sha(PARENT/'cache'/role/'INDEX.json'),'matrix':index['matrices']['prefix']}
        print('VERIFIED_CACHE',role,len(rr),flush=True)
    save_npz(RUN/'fit_arrays.npz',labels=y,weights=ww,base_weights=wb,ids=np.asarray([opaque(r['id']) for r in rows]))
    old=load_checked(PARENT_MODEL)
    if old.features.dimension!=56798 or old.strong.classes_.tolist()!=list(range(5)):raise ValueError('Reference LR/features incompatible')
    with physical(MODEL/'feature_reference.joblib').open('xb') as f:
        joblib.dump({'features':old.features,'strong':old.strong},f,compress=3)
    # Immutable original experiment files are referenced, never rewritten.
    receipt={'created_utc':now(),'roles':role_info,'feature_dimension':56798,
       'class_order':CLASSES,'fit_arrays_sha256':sha(RUN/'fit_arrays.npz'),
       'feature_reference_sha256':sha(MODEL/'feature_reference.joblib'),
       'parent_model_lock_sha256':sha(PARENT_MODEL/'MODEL_LOCK.json'),
       'parent_bundle_sha256':sha(PARENT_MODEL/'bundle.pkl'),
       'lr_status':'frozen compatible same-data/features/effective-objective reference, not a new seed replicate',
       'lr_hyperparameters':old.strong.get_params(),'lr_selection_recipe':'historical C in {1,10}; selection safety constraints then misses, false alarms, F1, NLL; differs from V24 selection',
       'fit_units':{'original_http':68044,'weak_payload':31151,'admitted_v14_http':285},
       'weights':{'sum':float(ww.sum()),'min':float(ww.min()),'max':float(ww.max()),'formula':'.95 wb + .05 sum(wb) qold; qold .25 per normal/SQLi/CMDi/PT proportional to wb'},
       'no_v23_candidates':True,'no_closed_test':True}
    write(RUN/'REUSE.json',receipt)
    print('REUSE_READY',flush=True)
