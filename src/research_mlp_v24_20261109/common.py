"""Physical, version-specific paths and write-once experiment receipts."""
from pathlib import Path
import hashlib,json,platform,sys,time
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
NAME='mlp_dropout_v24_20261109'
RUN=ROOT/'experiments'/NAME
MODEL=ROOT/'models'/NAME
AUDIT=ROOT/'audits'/NAME
SOURCE=Path(__file__).resolve().parent
PARENT=ROOT/'experiments/repair_v17_20261104'
PARENT_MODEL=ROOT/'models/http_repair_v17_20261104/control'
CLASSES=('normal','sqli','xss','command_injection','path_traversal')
SEEDS=(17,42,73)
HEADS=('plain','dropout_det','dropout_mc64')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def physical(path):
    p=Path(path).absolute()
    if not p.is_relative_to(ROOT):raise ValueError('Path outside this project')
    for q in [p,*p.parents]:
        if q==ROOT.parent:break
        if q.exists() and (q.is_symlink() or q.is_junction()):raise ValueError('Physical destination required: '+str(q))
    return p

def write(path,obj):
    p=physical(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def save_npz(path,**values):
    p=physical(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**values)

def now():return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())

def opaque(value):return hashlib.sha256(str(value).encode('utf-8')).hexdigest()

def weight_digest(weights):
    h=hashlib.sha256()
    for w in weights:
        h.update(str(w.shape).encode());h.update(str(w.dtype).encode());h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()

def environment():
    import scipy,sklearn,joblib,threadpoolctl,importlib.metadata
    return {'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
            'machine':platform.machine(),'processor':platform.processor(),
            'dependencies':{k:importlib.metadata.version(k) for k in ('numpy','scipy','scikit-learn','joblib','threadpoolctl')},
            'threadpools':threadpoolctl.threadpool_info(),'no_installation':True}

def check_protocol():
    lock=read(RUN/'PROTOCOL_LOCK.json')
    if sha(RUN/'PROTOCOL.json')!=lock['sha256']:raise ValueError('Protocol changed')
    cfg=read(RUN/'PROTOCOL.json')
    for name,h in cfg['source_files'].items():
        if sha(ROOT/name)!=h:raise ValueError('Locked source changed: '+name)
    for name,h in cfg['small_inputs'].items():
        if sha(ROOT/name)!=h:raise ValueError('Locked input changed: '+name)
    return cfg
