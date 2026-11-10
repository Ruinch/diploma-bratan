"""Frozen compatible LR context; never retrain or conflate historical selection rules."""
import joblib
import numpy as np
from .common import *
from .data import matrix,role_data
from .metrics import calibrate,temperature,basic,review

def load():
    check_protocol();rr=read(RUN/'REUSE.json')
    if sha(MODEL/'feature_reference.joblib')!=rr['feature_reference_sha256']:raise ValueError('LR/features changed')
    return joblib.load(MODEL/'feature_reference.joblib')['strong']

def calibrate_lr():
    if not (RUN/'TRAINING_COMPLETE.json').exists():raise RuntimeError('Training not finished')
    lr=load();_,y=role_data('calibration');p=lr.predict_proba(matrix('calibration'))
    fit=calibrate(p,y)
    write(MODEL/'LR_CALIBRATION.json',{'created_utc':now(),'calibration':fit,'frozen_reference':True,'feature_reference_sha256':sha(MODEL/'feature_reference.joblib'),'protocol_sha256':sha(RUN/'PROTOCOL.json')})

def evaluate_lr():
    if not (RUN/'CALIBRATION_COMPLETE.json').exists():raise RuntimeError('All MLP calibrations must precede diagnostics')
    lr=load();c=read(MODEL/'LR_CALIBRATION.json')
    if c['feature_reference_sha256']!=sha(MODEL/'feature_reference.joblib'):raise ValueError('Changed LR binding')
    for role in ('internal','external'):
        rows,y=role_data(role);p=lr.predict_proba(matrix(role));pc=temperature(p,c['calibration']['temperature']);ids=np.asarray([opaque(r['id']) for r in rows])
        save_npz(RUN/'evaluation'/f'{role}_LR.npz',labels=y,ids=ids,raw_p=p,p=pc)
        write(RUN/'evaluation'/f'{role}_LR.json',{'role':role,'status':'frozen compatible LR contextual baseline, not re-trained','raw':basic(y,p),'calibrated':basic(y,pc),'review80':review(y,p,1-p.max(1),ids)})
