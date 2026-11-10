"""Paired fresh starts; equal update budgets; selection-only checkpointing."""
import hashlib,time
import numpy as np
from threadpoolctl import threadpool_limits
from .common import *
from .modeling import Network
from .metrics import basic
from .data import matrix

def training_mask(rng,n,hidden,dropout):
    """Consume the same U stream in both arms, including dropout=0."""
    if not 0<=dropout<1:raise ValueError('Invalid dropout')
    return (rng.random((n,hidden))>=dropout).astype(np.float32)/(1-dropout)

def adam_update(weights,grads,moments,variances,step,learning_rate):
    for j,g in enumerate(grads):
        moments[j]*=.9;moments[j]+=.1*g
        variances[j]*=.999;variances[j]+=.001*g*g
        weights[j]-=learning_rate*(moments[j]/(1-.9**step))/(np.sqrt(variances[j]/(1-.999**step))+1e-8)

def fit_seed(seed):
    cfg=check_protocol()
    if seed not in SEEDS:raise ValueError('Unregistered seed')
    folder=physical(MODEL/f'seed{seed}');folder.mkdir(exist_ok=True)
    write(folder/'TRAINING_STARTED.json',{'created_utc':now(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),'seed':seed})
    with np.load(RUN/'fit_arrays.npz',allow_pickle=False) as z:y=z['labels'];sw=z['weights']
    reuse=read(RUN/'REUSE.json')
    if sha(RUN/'fit_arrays.npz')!=reuse['fit_arrays_sha256']:raise ValueError('Fit arrays changed')
    x=matrix('fit');sx=matrix('selection');sy=np.array(read(PARENT/'cache/selection/INDEX.json')['labels'])
    hp=cfg['training'];results={'seed':seed,'protocol_sha256':sha(RUN/'PROTOCOL.json'),'arms':{}}
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for arm,dropout in (('plain',0.),('dropout',.1)):
            net=Network.initialize(x.shape[1],hp['hidden'],dropout,seed)
            initial=weight_digest(net.weights)
            order_rng=np.random.default_rng(seed+1000);mask_rng=np.random.default_rng(seed+2000)
            moments=[np.zeros_like(w) for w in net.weights];variances=[np.zeros_like(w) for w in net.weights]
            best_key=None;best_weights=None;best_epoch=None;history=[];step=0;beg=time.perf_counter();order_hash=hashlib.sha256()
            for epoch in range(1,hp['epochs']+1):
                order=order_rng.permutation(len(y));order_hash.update(order.astype('<i8').tobytes());total_loss=0.
                for start in range(0,len(y),hp['batch_size']):
                    ix=order[start:start+hp['batch_size']]
                    mask=training_mask(mask_rng,len(ix),hp['hidden'],dropout)
                    loss,grads=net.loss_gradient(x[ix],y[ix],mask,hp['weight_decay'],sw[ix])
                    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads):raise ArithmeticError('Non-finite training')
                    step+=1;adam_update(net.weights,grads,moments,variances,step,hp['learning_rate'])
                    total_loss+=loss*len(ix)
                # Deterministic checkpoint selector for both recipes, never MC or development scores.
                probs=np.concatenate([net.predict_proba(sx[i:i+512]) for i in range(0,len(sy),512)])
                metric=basic(sy,probs);key=(-metric['macro_f1_full5'],metric['nll'],epoch)
                if best_key is None or key<best_key:
                    best_key=key;best_weights=[w.copy() for w in net.weights];best_epoch=epoch
                rec={'epoch':epoch,'step':step,'weighted_training_loss_with_l2':total_loss/len(y),'selection_macro_f1':metric['macro_f1_full5'],'selection_nll':metric['nll'],'elapsed_seconds':time.perf_counter()-beg}
                history.append(rec)
                with (folder/f'{arm}_progress.jsonl').open('a',encoding='utf-8') as f:f.write(__import__('json').dumps(rec,allow_nan=False)+'\n')
                print('V24_EPOCH',seed,arm,epoch,'F1',round(metric['macro_f1_full5'],6),'seconds',round(rec['elapsed_seconds'],1),flush=True)
            save_npz(folder/f'{arm}.npz',**{f'w{i}':w for i,w in enumerate(best_weights)})
            results['arms'][arm]={'dropout_training':dropout,'initial_weights_sha256':initial,'epoch_order_sha256':order_hash.hexdigest(),
                 'selected_epoch':best_epoch,'selected_macro_f1':-best_key[0],'selected_nll':best_key[1],
                 'updates':step,'epochs_completed':hp['epochs'],'wall_seconds':time.perf_counter()-beg,
                 'weights_sha256':sha(folder/f'{arm}.npz'),'history':history}
    a,b=results['arms'].values()
    if a['initial_weights_sha256']!=b['initial_weights_sha256'] or a['epoch_order_sha256']!=b['epoch_order_sha256'] or a['updates']!=b['updates']:raise AssertionError('Pairing broken')
    write(folder/'train_results.json',results)
    print('V24_SEED_COMPLETE',seed,flush=True)

def complete_training():
    check_protocol();files={}
    for seed in SEEDS:
        folder=MODEL/f'seed{seed}';rr=read(folder/'train_results.json')
        for arm in ('plain','dropout'):
            if sha(folder/f'{arm}.npz')!=rr['arms'][arm]['weights_sha256']:raise ValueError('Changed selected weights')
        files[str(seed)]={'train_results_sha256':sha(folder/'train_results.json'),'plain_sha256':sha(folder/'plain.npz'),'dropout_sha256':sha(folder/'dropout.npz')}
    write(RUN/'TRAINING_COMPLETE.json',{'created_utc':now(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),'seeds':files})
