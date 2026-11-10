"""Physical write-once V31 paths and predeclared probe conditions."""
from pathlib import Path
import json
import numpy as np
from src.research_mlp_v24_20261109.common import (
    sha, read, physical, now, opaque, weight_digest, environment,
)

ROOT = Path(__file__).resolve().parents[2]
NAME = 'representation_probe_v31_20261110'
RUN = ROOT/'experiments'/NAME
MODEL = ROOT/'models'/NAME
SOURCE = Path(__file__).resolve().parent
V24_RUN = ROOT/'experiments/mlp_dropout_v24_20261109'
V29_RUN = ROOT/'experiments/retention_head_v29_20261110'
V17_RUN = ROOT/'experiments/repair_v17_20261104'
CLASSES = ('normal','sqli','xss','command_injection','path_traversal')
SEEDS = (17,42,73)
REPRESENTATIONS = ('raw',)+tuple(f'hidden_{recipe}_seed{seed}' for seed in SEEDS for recipe in ('plain','dropout'))
C_GRID = (.1,1.,10.)
TRAINING = {'C_grid':list(C_GRID),'solver':'lbfgs','tol':1e-4,'max_iter':1000,
            'fit_intercept':True,'blas_threads_per_worker':4}
SCALING = {'method':'fit_only_global_weighted_RMS','denominator':'sum_fit_weights',
           'centering':False,'row_normalization':False,'column_normalization':False}
SELECTION = {'role':'selection','ranking':['max_macro_f1_full5','min_raw_nll','min_C'],
             'nonconvergence_ineligible':True}
DECISION_POLICY = {'attack_multiplier':1.5,'before_temperature':True}


def relative(path):return Path(path).relative_to(ROOT).as_posix()


def write(path,value):
    path = physical(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,ensure_ascii=False,indent=2,allow_nan=False);handle.write('\n')


def save_npz(path,**values):
    path = physical(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as handle:np.savez_compressed(handle,**values)


def absent(paths):
    for path in paths:
        physical(path)
        if path.exists():raise FileExistsError('Preserve write-once artifact: '+str(path))


def validate_config(cfg):
    for key,value in (('representations',list(REPRESENTATIONS)),('class_order',list(CLASSES)),
                      ('training',TRAINING),('scaling',SCALING),('selection',SELECTION),
                      ('decision_policy',DECISION_POLICY)):
        if cfg.get(key) != value:raise ValueError('Unexpected registered V31 '+key)
    return cfg


def check_protocol():
    lock = read(RUN/'PROTOCOL_LOCK.json')
    if sha(RUN/'PROTOCOL.json') != lock['sha256']:raise ValueError('Changed V31 protocol')
    cfg = validate_config(read(RUN/'PROTOCOL.json'))
    for field in ('source_files','small_inputs'):
        if not cfg.get(field):raise ValueError('Missing immutable bindings: '+field)
        for name,digest in cfg[field].items():
            if sha(physical(ROOT/name)) != digest:raise ValueError('Changed locked input: '+name)
    # Parent sources, caches and their original preparation receipts stay sealed.
    from src.research_retention_v29_20261110.common import check_protocol as parent_check
    parent_check()
    return cfg


def encoder_key(representation):
    if representation not in REPRESENTATIONS or representation == 'raw':raise ValueError('No registered hidden encoder')
    _,recipe,seed = representation.split('_')
    return int(seed.removeprefix('seed')),recipe


def candidate_folder(representation,C):
    if representation not in REPRESENTATIONS or float(C) not in C_GRID:raise ValueError('Unregistered linear probe')
    return physical(MODEL/representation/('C'+format(float(C),'g')))


def representation_folder(representation):
    if representation not in REPRESENTATIONS:raise ValueError('Unregistered representation')
    return physical(MODEL/representation)
