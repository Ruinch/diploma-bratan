"""Read-only old fit/selection caches; no V28 supplemental units enter V31."""
import inspect
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .modeling import weighted_rms_stats,scaled
from src.research_mlp_v24_20261109.data import matrix
from src.research_mlp_v24_20261109.modeling import load_network
from src.research_repair_v26_20261109.data import input_text,role_data


def _arrays():
    parent = read(V24_RUN/'REUSE.json');path = V24_RUN/'fit_arrays.npz'
    if sha(path) != parent['fit_arrays_sha256']:raise ValueError('Changed original fit arrays')
    with np.load(path,allow_pickle=False) as z:y,w,ids = (z[k].copy() for k in ('labels','weights','ids'))
    ix = read(V17_RUN/'cache/fit/INDEX.json')
    if (len(y) != 99480 or y.tolist() != ix['labels'] or
        ids.tolist() != [opaque(k) for k in ix['ids']] or not np.isfinite(w).all() or (w <= 0).any() or not np.isclose(w.mean(),1.)):
        raise ValueError('Original fit order/labels/mean-one weights differ')
    return y,w,ids


def _cache_entry(representation):
    seed,recipe = encoder_key(representation)
    return read(V29_RUN/'REUSE.json')['cached_prefixes'][f'{seed}/{recipe}']


def _hidden(representation,role,verify=True):
    if role not in ('fit','selection'):raise ValueError('Only fit/selection H caches are reused')
    item = _cache_entry(representation)['activations'][role];path = physical(ROOT/item['path'])
    if verify and sha(path) != item['sha256']:raise ValueError('Frozen H cache changed')
    a = np.load(path,allow_pickle=False,mmap_mode='r')
    if a.dtype != np.float32 or list(a.shape) != item['shape'] or a.shape[1] != 64:raise ValueError('Wrong H cache shape/type')
    return a


def encoder(representation):
    seed,recipe = encoder_key(representation);item = _cache_entry(representation)
    path = physical(ROOT/item['starting_checkpoint_path'])
    if sha(path) != item['starting_checkpoint_sha256']:raise ValueError('Frozen V26 encoder changed')
    net = load_network(path,0. if recipe == 'plain' else .1,seed)
    if weight_digest(net.weights[:2]) != item['prefix_digest']:raise ValueError('Frozen encoder prefix differs')
    return net


def prepare():
    """Read only fit/selection features, no classifier fitting or test predictions."""
    absent([RUN/'REUSE.json'])
    validate_config(read(RUN/'PROTOCOL.json'))
    from src.research_retention_v29_20261110.common import check_protocol as parent_check
    parent_check()
    y,w,_ = _arrays();v24 = read(V24_RUN/'REUSE.json');v29 = read(V29_RUN/'REUSE.json')
    if sha(V24_RUN/'fit_arrays.npz') != v29['parent_fit_arrays_sha256']:raise ValueError('Cached H used different old fit arrays')
    with np.load(V29_RUN/'fit_arrays.npz',allow_pickle=False) as z:
        if sha(V29_RUN/'fit_arrays.npz') != v29['fit_arrays_sha256'] or not np.array_equal(z['labels'],y) or not np.array_equal(z['weights'],w):
            raise ValueError('Cached H labels/weights differ from original fit')
        sy = z['selection_labels'].copy()
    if len(sy) != 23178 or sy.tolist() != read(V17_RUN/'cache/selection/INDEX.json')['labels']:raise ValueError('Selection cache order differs')
    raw_fit,raw_selection = matrix('fit',verify=True),matrix('selection',verify=True)
    if raw_fit.shape != (99480,56798) or raw_selection.shape != (23178,56798):raise ValueError('Wrong original sparse shapes')
    entries = {}
    with threadpool_limits(limits=4):
        for representation in REPRESENTATIONS:
            xx = raw_fit if representation == 'raw' else _hidden(representation,'fit')
            item = {'dimension':int(xx.shape[1]),'RMS':weighted_rms_stats(xx,w)}
            if representation != 'raw':
                item['encoder'] = _cache_entry(representation)
                # Do not bind or read the unrelated 200-unit supplemental cache.
                item['encoder'] = {k:v for k,v in item['encoder'].items() if k != 'activations'}
                item['activations'] = {role:_cache_entry(representation)['activations'][role] for role in ('fit','selection')}
                net = encoder(representation)
                for role,raw in (('fit',raw_fit),('selection',raw_selection)):
                    hh = xx if role == 'fit' else _hidden(representation,role)
                    ix = np.linspace(0,raw.shape[0]-1,31,dtype=int)
                    if not np.array_equal(net.hidden(raw[ix]),hh[ix]):raise ValueError('Cached/direct prefix mismatch')
                item['fit_selection_direct_cache_checked_rows'] = 62
            entries[representation] = item
            print('V31_RMS_PREPARED',representation,item['RMS']['rms'],flush=True)
    import sklearn.linear_model._logistic as logistic
    logistic_source = Path(inspect.getfile(logistic))
    write(RUN/'REUSE.json',{'schema':'v31-linear-probe-reuse-1','created_utc':now(),
        'parent_v24_reuse_sha256':sha(V24_RUN/'REUSE.json'),'parent_v29_reuse_sha256':sha(V29_RUN/'REUSE.json'),
        'fit_arrays_path':relative(V24_RUN/'fit_arrays.npz'),'fit_arrays_sha256':sha(V24_RUN/'fit_arrays.npz'),
        'fit_n':len(y),'selection_n':len(sy),'fit_class_counts':dict(zip(CLASSES,np.bincount(y,minlength=5).tolist())),
        'weights_sum':float(w.sum()),'weights_mean':float(w.mean()),'representations':entries,
        'raw_roles':{role:v24['roles'][role] for role in ('fit','selection')},
        'feature_reference_path':relative(ROOT/'models/mlp_dropout_v24_20261109/feature_reference.joblib'),
        'feature_reference_sha256':v24['feature_reference_sha256'],
        'sklearn_logistic_source_path':str(logistic_source),'sklearn_logistic_source_sha256':sha(logistic_source),
        'environment':environment(),'new_fit_rows':0,'supplement_rows_used':0,
        'new_activation_files_created':False,'new_data_or_features':False,
        'no_prediction_or_fit_in_prepare':True,'new_closed_test':False})


def reuse_state():
    reuse = read(RUN/'REUSE.json')
    if sha(V24_RUN/'REUSE.json') != reuse['parent_v24_reuse_sha256'] or sha(V29_RUN/'REUSE.json') != reuse['parent_v29_reuse_sha256']:
        raise ValueError('Changed parent reuse binding')
    if sha(ROOT/reuse['fit_arrays_path']) != reuse['fit_arrays_sha256']:raise ValueError('Changed original fit arrays')
    if sha(Path(reuse['sklearn_logistic_source_path'])) != reuse['sklearn_logistic_source_sha256']:raise ValueError('Changed installed solver source')
    return reuse


def training_data(representation):
    if representation not in REPRESENTATIONS:raise ValueError('Unregistered representation')
    reuse = reuse_state();y,w,ids = _arrays()
    x = matrix('fit',verify=True) if representation == 'raw' else _hidden(representation,'fit')
    return scaled(x,reuse['representations'][representation]['RMS']['rms']),y,w,ids


def selection_data(representation):
    reuse = reuse_state();index = read(V17_RUN/'cache/selection/INDEX.json')
    if sha(V17_RUN/'cache/selection/INDEX.json') != reuse['raw_roles']['selection']['index_sha256']:raise ValueError('Changed selection ordering')
    x = matrix('selection',verify=True) if representation == 'raw' else _hidden(representation,'selection')
    y = np.asarray(index['labels'],np.int64);ids = np.asarray([opaque(k) for k in index['ids']])
    return scaled(x,reuse['representations'][representation]['RMS']['rms']),y,ids


def transform_role(representation,raw):
    reuse = reuse_state()
    if representation == 'raw':x = raw
    else:
        net = encoder(representation);x = np.empty((raw.shape[0],64),np.float32)
        for start in range(0,raw.shape[0],512):x[start:start+512] = net.hidden(raw[start:start+512])
    return scaled(x,reuse['representations'][representation]['RMS']['rms'])
