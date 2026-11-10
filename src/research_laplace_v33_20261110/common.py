"""Write-once V33 paths and prospectively fixed numerical conditions."""
from pathlib import Path
import json
import numpy as np
from src.research_mlp_v24_20261109.common import sha,read,physical,now,opaque,weight_digest,environment
from src.research_probe_v31_20261110.common import REPRESENTATIONS as PARENT_REPRESENTATIONS,CLASSES

ROOT = Path(__file__).resolve().parents[2]
NAME = 'last_layer_laplace_v33_20261110'
RUN = ROOT/'experiments'/NAME
MODEL = ROOT/'models'/NAME
SOURCE = Path(__file__).resolve().parent
V31_RUN = ROOT/'experiments/representation_probe_v31_20261110'
V31_MODEL = ROOT/'models/representation_probe_v31_20261110'
REPRESENTATIONS = PARENT_REPRESENTATIONS[1:]
HEADS = ('map','mc16','mc64','mc256')
TRAINING = {'max_newton_steps':25,'armijo_c1':1e-4,'max_halvings':30,
    'armijo_roundoff_epsilon_multiplier':32,'newton_decrement_half_tolerance':1e-8,
    'symmetry_relative_tolerance':1e-10,'cholesky_relative_residual_tolerance':1e-10,
    'covariance_relative_residual_tolerance':1e-7,'blas_threads_per_worker':4}
POSTERIOR = {'dimension':260,'reference_class':0,
    'prior':'R=I4-ones4/5 on slopes only;1/C;flatintercept','bank_seed':331017,
    'draw_counts':[16,64,256],'secondary_bank_seed':331027,'secondary_draws':64}
DECISION_POLICY = {'attack_multiplier':1.5,'before_temperature':True}


def relative(path):return Path(path).relative_to(ROOT).as_posix()


def write(path,value):
    path=physical(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def save_npz(path,**values):
    path=physical(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:np.savez_compressed(f,**values)


def absent(paths):
    for path in paths:
        physical(path)
        if path.exists():raise FileExistsError('Preserve immutable artifact: '+str(path))


def folder(representation):
    if representation not in REPRESENTATIONS:raise ValueError('Unregistered V33 representation')
    return physical(MODEL/representation)


def validate_config(cfg):
    for key,value in (('representations',list(REPRESENTATIONS)),('class_order',list(CLASSES)),
        ('heads',list(HEADS)),('training',TRAINING),('posterior',POSTERIOR),('decision_policy',DECISION_POLICY)):
        if cfg.get(key)!=value:raise ValueError('Unexpected V33 registered '+key)
    return cfg


def check_protocol():
    lock=read(RUN/'PROTOCOL_LOCK.json')
    if sha(RUN/'PROTOCOL.json')!=lock['sha256']:raise ValueError('Changed V33 protocol')
    cfg=validate_config(read(RUN/'PROTOCOL.json'))
    for key in ('source_files','small_inputs'):
        if not cfg.get(key):raise ValueError('Missing registered bindings')
        for path,digest in cfg[key].items():
            if sha(physical(ROOT/path))!=digest:raise ValueError('Changed registered input: '+path)
    from src.research_probe_v31_20261110.common import check_protocol as parent_check
    parent_check()
    return cfg
