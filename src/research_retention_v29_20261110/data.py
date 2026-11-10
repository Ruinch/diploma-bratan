"""Cache fixed ReLU prefixes for old fit, selection and the admitted V28 data."""
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from src.research_targeted_v28_20261109.data import input_text, role_data
from src.research_targeted_v28_20261109.data import training_data as parent_training_data
from src.research_mlp_v24_20261109.data import matrix
from src.research_mlp_v24_20261109.modeling import load_network


def prefix_digest(weights):
    return weight_digest(weights[:2])


def prepare():
    """No fit or evaluation predictions: only immutable old feature activations."""
    absent([RUN/'REUSE.json', RUN/'CACHE_STARTED.json'])
    from src.research_targeted_v28_20261109.common import check_protocol as parent_check
    parent_check()
    cfg = read(RUN/'PROTOCOL.json')
    hp = cfg['training']
    x,y,w,ux,uy,q = parent_training_data()
    sx = matrix('selection',verify=True)
    sy = np.asarray(read(V17_RUN/'cache/selection/INDEX.json')['labels'],np.int64)
    parent = read(V28_RUN/'REUSE.json')
    write(RUN/'CACHE_STARTED.json',{'created_utc':now(),'parent_reuse_sha256':sha(V28_RUN/'REUSE.json'),
        'roles':['fit','selection','supplement'],'model_fit_performed':False,
        'evaluation_predictions_performed':False})
    cache = {}
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for seed in SEEDS:
            for recipe in RECIPES:
                path = starting_checkpoint(seed,recipe)
                net = load_network(path,RECIPES[recipe],seed)
                entries = {}
                for name,xx in (('fit',x),('selection',sx),('supplement',ux)):
                    destination = physical(RUN/'hidden_cache'/f'seed{seed}'/recipe/(name+'.npy'))
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    if destination.exists():
                        raise FileExistsError(destination)
                    h = np.empty((xx.shape[0],hp['hidden']),np.float32)
                    for start in range(0,xx.shape[0],512):
                        h[start:start+512] = net.hidden(xx[start:start+512])
                    if not np.isfinite(h).all() or (h < 0).any():
                        raise ValueError('Invalid frozen hidden activations')
                    with destination.open('xb') as handle:
                        np.save(handle,h,allow_pickle=False)
                    entries[name] = {'path':relative(destination),'sha256':sha(destination),'shape':list(h.shape)}
                cache[f'{seed}/{recipe}'] = {'starting_checkpoint_path':relative(path),
                    'starting_checkpoint_sha256':sha(path),'prefix_digest':prefix_digest(net.weights),
                    'teacher_head_digest':weight_digest(net.weights[2:]),'activations':entries}
                print('V29_PREFIX_CACHED',seed,recipe,flush=True)
    save_npz(RUN/'fit_arrays.npz',labels=y,weights=w,supplement_labels=uy,q=q,selection_labels=sy)
    write(RUN/'REUSE.json',{'schema':'v29-frozen-prefix-reuse-1','created_utc':now(),
        'parent_v28_reuse_sha256':sha(V28_RUN/'REUSE.json'),
        'parent_fit_arrays_sha256':sha(V24_RUN/'fit_arrays.npz'),
        'parent_supplement_arrays_sha256':sha(V28_RUN/'supplement_arrays.npz'),
        'parent_supplement_features_sha256':sha(V28_RUN/'supplement_features.npz'),
        'fit_arrays_sha256':sha(RUN/'fit_arrays.npz'),'cached_prefixes':cache,
        'feature_reference_path':parent['feature_reference_path'],
        'feature_reference_sha256':parent['feature_reference_sha256'],
        'feature_dimension':56798,'hidden_dimension':64,'fit_n':len(y),
        'selection_n':len(sy),'supplement_count':len(uy),
        'supplement_class_counts':parent['supplement_class_counts'],
        'supplement_sampling_audit':parent['supplement_sampling_audit'],
        'roles':parent['roles'],'input_fields':['method','url','body'],
        'new_data_or_features':False,'V28_targeted_checkpoints_used':False,
        'evaluation_predictions_performed':False})


def training_data(seed,recipe):
    reuse = read(RUN/'REUSE.json')
    if sha(RUN/'fit_arrays.npz') != reuse['fit_arrays_sha256']:
        raise ValueError('Changed head-training arrays')
    entry = reuse['cached_prefixes'][f'{seed}/{recipe}']
    path = starting_checkpoint(seed,recipe)
    if sha(path) != entry['starting_checkpoint_sha256']:
        raise ValueError('Changed cached prefix start')
    net = load_network(path,RECIPES[recipe],seed)
    if prefix_digest(net.weights) != entry['prefix_digest'] or weight_digest(net.weights[2:]) != entry['teacher_head_digest']:
        raise ValueError('Cached start parameters differ')
    hidden = {}
    for role,item in entry['activations'].items():
        path = physical(ROOT/item['path'])
        if sha(path) != item['sha256']:
            raise ValueError('Changed frozen activation cache')
        a = np.load(path,allow_pickle=False,mmap_mode='r')
        if a.dtype != np.float32 or list(a.shape) != item['shape'] or a.shape[1] != 64:
            raise ValueError('Unexpected hidden cache shape/type')
        hidden[role] = a
    with np.load(RUN/'fit_arrays.npz',allow_pickle=False) as z:
        y,w,uy,q,sy = [z[k].copy() for k in ('labels','weights','supplement_labels','q','selection_labels')]
    if hidden['fit'].shape[0] != len(y) or len(y) != 99480 or hidden['selection'].shape[0] != len(sy) or len(sy) != 23178 or hidden['supplement'].shape[0] != len(uy):
        raise ValueError('Cached role labels do not align')
    if not np.isclose(w.mean(),1.) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('Invalid original mean-one sample weights')
    if q.shape != uy.shape or not np.isclose(q.sum(),1.,atol=1e-12,rtol=0) or not np.isfinite(q).all() or (q <= 0).any():
        raise ValueError('Invalid inherited new-data distribution')
    return net,hidden,y,w,uy,q,sy
