"""Frozen-prefix head adaptation, paired old-data knowledge retention."""
import hashlib
import json
import time
import numpy as np
from scipy.special import logsumexp,softmax
from threadpoolctl import threadpool_limits
from .common import *
from .data import training_data,prefix_digest
from src.research_mlp_v24_20261109 import metrics
from src.research_mlp_v24_20261109.training import training_mask,adam_update
from src.research_targeted_v28_20261109.training import draw_extra_indices


def immutable_teacher(head):
    teacher = [a.copy() for a in head]
    for a in teacher:a.setflags(write=False)
    return teacher


def head_loss_gradient(head,teacher,h,y,mask,w,*,extra,retention=1.,temperature=2.,fraction=.05,weight_decay=1e-5):
    """.95 BCE+.05 SCE+lambda*T² weighted KL(teacher||student)+head L2.

    The retention term is NOT multiplied by .95. Teacher and student receive
    exactly the same old hidden activations/dropout masks; teacher forward is
    evaluated even when lambda=0. Each risk divides by its batch row count.
    """
    if (not np.isfinite(retention) or retention < 0 or not np.isfinite(temperature) or temperature <= 0 or
        not np.isfinite(fraction) or not 0 <= fraction <= 1 or not np.isfinite(weight_decay) or weight_decay < 0):
        raise ValueError('Invalid finite loss hyperparameters')
    eh,ey,emask = extra
    for hh,yy,mm,ww in ((h,y,mask,w),(eh,ey,emask,np.ones(len(ey)))):
        yy,ww = np.asarray(yy),np.asarray(ww)
        if (yy.ndim != 1 or not len(yy) or yy.dtype.kind not in 'iu' or (yy < 0).any() or (yy >= 5).any() or
            hh.shape != (len(yy),head[0].shape[0]) or mm.shape != hh.shape or
            not np.isfinite(hh).all() or not np.isfinite(mm).all() or (mm < 0).any() or
            ww.shape != yy.shape or not np.isfinite(ww).all() or (ww < 0).any()):
            raise ValueError('Finite aligned head batch/mask/weights required')
    d,ed = h*mask,eh*emask
    logits = np.asarray(d@head[0]+head[1],np.float64)
    extra_logits = np.asarray(ed@head[0]+head[1],np.float64)
    teacher_logits = np.asarray(d@teacher[0]+teacher[1],np.float64)
    lp = logits-logsumexp(logits,axis=1,keepdims=True)
    elp = extra_logits-logsumexp(extra_logits,axis=1,keepdims=True)
    student_t = logits/temperature
    teacher_t = teacher_logits/temperature
    slp = student_t-logsumexp(student_t,axis=1,keepdims=True)
    tlp = teacher_t-logsumexp(teacher_t,axis=1,keepdims=True)
    pt,ps = np.exp(tlp),np.exp(slp)
    w = np.asarray(w,np.float64)
    old_ce = float(-np.mean(w*lp[np.arange(len(y)),y]))
    extra_ce = float(-np.mean(elp[np.arange(len(ey)),ey]))
    kl = float(np.mean(w*np.sum(pt*(tlp-slp),axis=1)))
    old_delta = np.exp(lp);old_delta[np.arange(len(y)),y] -= 1
    old_delta *= (1-fraction)
    old_delta += retention*temperature*(ps-pt)
    old_delta *= (w/len(y))[:,None]
    extra_delta = np.exp(elp);extra_delta[np.arange(len(ey)),ey] -= 1
    extra_delta *= fraction/len(ey)
    gradients = [d.T@old_delta+ed.T@extra_delta+weight_decay*head[0],
                 old_delta.sum(0)+extra_delta.sum(0)+weight_decay*head[1]]
    l2 = .5*weight_decay*sum(float(np.square(a.astype(np.float64)).sum()) for a in head)
    loss = (1-fraction)*old_ce+fraction*extra_ce+retention*temperature**2*kl+l2
    return float(loss),gradients,{'old_ce':old_ce,'extra_ce':extra_ce,'old_KL':kl,
        'scaled_retention':float(retention*temperature**2*kl),'head_l2':float(l2)}


def predict_hidden(net,h,mc=False):
    """Same float32 hidden/output arithmetic and MC bank as full Network."""
    output = []
    bank = net.mask_bank(64,7151) if mc else None
    for start in range(0,len(h),512):
        hh = h[start:start+512]
        if mc:
            draws = np.asarray([softmax(np.asarray((hh*m)@net.weights[2]+net.weights[3],np.float64),axis=1) for m in bank])
            draws /= draws.sum(2,keepdims=True)
            p = draws.mean(0);p /= p.sum(1,keepdims=True)
        else:p = softmax(np.asarray(hh@net.weights[2]+net.weights[3],np.float64),axis=1)
        output.append(p)
    return np.concatenate(output)


def fixed_odds15(p):
    p = metrics.probability(p)
    q = p.copy();q[:,1:] *= 1.5;q /= q.sum(1,keepdims=True)
    return q


def classification(y,p):
    full = metrics.basic(y,p)
    return {k:full[k] for k in ('n','accuracy','confusion','macro_f1_full5','macro_f1_supported',
        'attack_misses','false_alarms','per_class')}


def selection_metrics(net,h,y,recipe):
    raw = predict_hidden(net,h,mc=recipe=='dropout')
    return {'raw':metrics.basic(y,raw),'fixed_odds15':classification(y,fixed_odds15(raw)),
            'prediction_head':'MC64' if recipe=='dropout' else 'plain'}


def selection_eligibility(metric,parent):
    for policy in ('raw','fixed_odds15'):
        a,b = metric[policy],parent[policy]
        ac,bc = np.asarray(a['confusion']),np.asarray(b['confusion'])
        if (a['accuracy'] < b['accuracy'] or a['macro_f1_full5'] < b['macro_f1_full5'] or
            a['false_alarms']['count'] > b['false_alarms']['count'] or
            (np.diag(ac) < np.diag(bc)).any() or (ac[1:,0] > bc[1:,0]).any()):
            return False
    return True


def selection_key(metric,parent,epoch):
    p = metric['fixed_odds15']
    errors = p['n']-int(np.trace(p['confusion']))
    return (not selection_eligibility(metric,parent),errors,p['attack_misses']['count'],
        p['false_alarms']['count'],-p['macro_f1_full5'],metric['raw']['nll'],epoch)


def random_streams(seed):
    return tuple(np.random.default_rng(seed+offset) for offset in (290100,290200,290300,290400))


def fit(arm,seed,recipe):
    cfg = check_protocol();folder = job_folder(arm,seed,recipe)
    absent([folder/'TRAINING_STARTED.json',folder/'network.npz',folder/'train_results.json',folder/'progress.jsonl'])
    if (RUN/'TRAINING_COMPLETE.json').exists() or (RUN/'CALIBRATION_COMPLETE.json').exists():
        raise ValueError('Training stage already complete')
    net,hidden,y,w,uy,q,sy = training_data(seed,recipe)
    start = starting_checkpoint(seed,recipe);prefix = prefix_digest(net.weights)
    teacher = immutable_teacher(net.weights[2:]);teacher_digest = weight_digest(teacher)
    initial = weight_digest(net.weights)
    write(folder/'TRAINING_STARTED.json',{'created_utc':now(),'arm':arm,'seed':seed,'recipe':recipe,
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'starting_checkpoint_path':relative(start),
        'starting_checkpoint_sha256':sha(start),'prefix_digest':prefix,'teacher_head_digest':teacher_digest})
    hp = cfg['training'];head = net.weights[2:]
    moments,variances = [np.zeros_like(a) for a in head],[np.zeros_like(a) for a in head]
    order_rng,mask_rng,extra_rng,extra_mask_rng = random_streams(seed)
    hashes = {k:hashlib.sha256() for k in ('base_order','base_masks','extra_uniforms','extra_indices','extra_masks')}
    history,step,parent,best,best_weights,best_epoch = [],0,None,None,None,None
    began = time.perf_counter()
    with threadpool_limits(limits=hp['blas_threads_per_worker']):
        for epoch in range(hp['epochs']+1):
            losses,kls = [],[]
            if epoch:
                order = order_rng.permutation(len(y));hashes['base_order'].update(order.astype('<i8').tobytes())
                for offset in range(0,len(y),hp['batch_size']):
                    ix = order[offset:offset+hp['batch_size']]
                    mask = training_mask(mask_rng,len(ix),64,RECIPES[recipe])
                    u = extra_rng.random(hp['extra_batch_size']);ei = draw_extra_indices(u,q=q)
                    emask = training_mask(extra_mask_rng,len(ei),64,RECIPES[recipe])
                    for name,value,dtype in (('base_masks',mask,'<f4'),('extra_uniforms',u,'<f8'),
                        ('extra_indices',ei,'<i8'),('extra_masks',emask,'<f4')):
                        hashes[name].update(value.astype(dtype).tobytes())
                    loss,g,parts = head_loss_gradient(head,teacher,hidden['fit'][ix],y[ix],mask,w[ix],
                        extra=(hidden['supplement'][ei],uy[ei],emask),retention=LAMBDAS[arm],
                        temperature=TEMPERATURE,fraction=hp['extra_fraction'],weight_decay=hp['weight_decay'])
                    if not np.isfinite(loss) or any(not np.isfinite(a).all() for a in g):
                        raise ArithmeticError('Nonfinite head loss/gradient')
                    step += 1;adam_update(head,g,moments,variances,step,hp['learning_rate'])
                    losses.append(loss*len(ix));kls.append(parts['old_KL']*len(ix))
            if prefix_digest(net.weights) != prefix or weight_digest(teacher) != teacher_digest:
                raise ValueError('Frozen prefix or teacher changed')
            metric = selection_metrics(net,hidden['selection'],sy,recipe)
            if parent is None:parent = metric
            key = selection_key(metric,parent,epoch)
            if best is None or key < best:
                best,best_weights,best_epoch = key,[a.copy() for a in net.weights],epoch
            record = {'epoch':epoch,'step':step,'selection':metric,'eligible':selection_eligibility(metric,parent),
                'training_loss':sum(losses)/len(y) if losses else None,
                'old_KL':sum(kls)/len(y) if kls else None,'elapsed_seconds':time.perf_counter()-began}
            history.append(record)
            with (folder/'progress.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
            print('V29_EPOCH',arm,seed,recipe,epoch,'raw',round(metric['raw']['accuracy'],6),
                  'fixed',round(metric['fixed_odds15']['accuracy'],6),'eligible',record['eligible'],flush=True)
    expected = hp['epochs']*((len(y)+hp['batch_size']-1)//hp['batch_size'])
    if step != expected or best[0] or prefix_digest(best_weights) != prefix:
        raise AssertionError('Registered budget/safe selection/frozen prefix failed')
    save_npz(folder/'network.npz',**{f'w{i}':a for i,a in enumerate(best_weights)})
    selected = history[best_epoch]['selection'];p = selected['fixed_odds15']
    write(folder/'train_results.json',{'schema':'v29-head-training-job-1','created_utc':now(),
        'arm':arm,'seed':seed,'recipe':recipe,'dropout_training':RECIPES[recipe],
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'starting_checkpoint_path':relative(start),
        'starting_checkpoint_sha256':sha(start),'initial_weights_sha256':initial,'prefix_digest':prefix,
        'teacher_head_digest':teacher_digest,'retention_lambda':LAMBDAS[arm],'temperature':TEMPERATURE,
        **{k+'_sha256':v.hexdigest() for k,v in hashes.items()},'selected_epoch':best_epoch,
        'selected_metrics':selected,'parent_selection':parent,'selected_eligible':True,
        'selected_total_errors':p['n']-int(np.trace(p['confusion'])),'selection_n':len(sy),
        'selected_attack_misses':p['attack_misses']['count'],'selected_false_alarms':p['false_alarms']['count'],
        'selected_macro_f1':p['macro_f1_full5'],'selected_nll':selected['raw']['nll'],
        'updates':step,'epochs_completed':hp['epochs'],'extra_rows_processed':step*hp['extra_batch_size'],
        'base_rows_processed':hp['epochs']*len(y),'weights_sha256':sha(folder/'network.npz'),
        'wall_seconds':time.perf_counter()-began,'history':history,'optimizer_reset':True,
        'trainable_arrays':['w2','w3'],'frozen_arrays':['w0','w1'],'teacher_computed_both_arms':True,
        'head_only_L2':True,'selection_role':'legacy_selection_only','V28_targeted_start_used':False})
    print('V29_JOB_COMPLETE',arm,seed,recipe,flush=True)


def arm_selection(records):
    scores = {}
    for arm in ARMS:
        rr = [records[(arm,s,r)] for s in SEEDS for r in RECIPES]
        if any(r['selection_n'] != 23178 for r in rr):raise ValueError('Wrong selection population')
        scores[arm] = {'total_errors':sum(r['selected_total_errors'] for r in rr),
            'total_attack_misses':sum(r['selected_attack_misses'] for r in rr),
            'total_false_alarms':sum(r['selected_false_alarms'] for r in rr),
            'mean_macro_f1':float(np.mean([r['selected_macro_f1'] for r in rr])),
            'mean_raw_nll':float(np.mean([r['selected_nll'] for r in rr])),
            'networks':len(rr),'selected_epochs':{f'{r["seed"]}/{r["recipe"]}':r['selected_epoch'] for r in rr}}
        scores[arm]['mean_accuracy'] = 1-scores[arm]['total_errors']/(6*23178)
    def key(a):
        s = scores[a]
        return (s['total_errors'],s['total_attack_misses'],s['total_false_alarms'],-s['mean_macro_f1'],s['mean_raw_nll'],ARMS.index(a))
    ranking = sorted(ARMS,key=key)
    return {'scores':scores,'ranking':ranking,'selected_arm':ranking[0],'role':'legacy_selection_only',
        'heads':'plain deterministic and dropout MC64 with fixed raw attack odds1.5',
        'raw_nll_tie_break':True,'primary_seed_fixed':17,'evaluation_not_used':True}


def training_state(require_complete=True):
    cfg = check_protocol();hp = cfg['training'];records = {};psha = sha(RUN/'PROTOCOL.json')
    epoch_updates = (99480+hp['batch_size']-1)//hp['batch_size']
    for arm in ARMS:
        for seed in SEEDS:
            for recipe in RECIPES:
                folder = job_folder(arm,seed,recipe);r = read(folder/'train_results.json')
                if (r['arm'],r['seed'],r['recipe']) != (arm,seed,recipe) or r['protocol_sha256'] != psha:
                    raise ValueError('Wrong registered head-training job')
                if (r['retention_lambda'] != LAMBDAS[arm] or r['temperature'] != TEMPERATURE or
                    r['dropout_training'] != RECIPES[recipe] or r['updates'] != epoch_updates*hp['epochs'] or
                    r['epochs_completed'] != hp['epochs'] or len(r['history']) != hp['epochs']+1 or
                    r['extra_rows_processed'] != r['updates']*hp['extra_batch_size'] or
                    r['base_rows_processed'] != 99480*hp['epochs'] or not r['selected_eligible']):
                    raise ValueError('Wrong objective/budget/selected eligibility')
                if sha(folder/'network.npz') != r['weights_sha256'] or sha(starting_checkpoint(seed,recipe)) != r['starting_checkpoint_sha256']:
                    raise ValueError('Changed selected/start weights')
                with np.load(folder/'network.npz',allow_pickle=False) as z:
                    if prefix_digest([z[f'w{i}'] for i in range(4)]) != r['prefix_digest']:
                        raise ValueError('Saved prefix differs from frozen cache')
                with np.load(starting_checkpoint(seed,recipe),allow_pickle=False) as z:
                    if prefix_digest([z[f'w{i}'] for i in range(4)]) != r['prefix_digest'] or weight_digest([z['w2'],z['w3']]) != r['teacher_head_digest']:
                        raise ValueError('Teacher/prefix differs from parent')
                keys = []
                for epoch,h in enumerate(r['history']):
                    if h['epoch'] != epoch or h['step'] != epoch*epoch_updates or h['eligible'] != selection_eligibility(h['selection'],r['parent_selection']):
                        raise ValueError('Invalid checkpoint history')
                    keys.append(selection_key(h['selection'],r['parent_selection'],epoch))
                best = min(range(len(keys)),key=lambda i:keys[i])
                if best != r['selected_epoch'] or r['selected_metrics'] != r['history'][best]['selection']:
                    raise ValueError('Checkpoint is not registered selector optimum')
                selected = r['selected_metrics'];p = selected['fixed_odds15']
                expected = {'selection_n':p['n'],'selected_total_errors':p['n']-int(np.trace(p['confusion'])),
                    'selected_attack_misses':p['attack_misses']['count'],'selected_false_alarms':p['false_alarms']['count'],
                    'selected_macro_f1':p['macro_f1_full5'],'selected_nll':selected['raw']['nll']}
                if any(r[k] != v for k,v in expected.items()):raise ValueError('Selected summary differs')
                records[(arm,seed,recipe)] = r
    for seed in SEEDS:
        for recipe in RECIPES:
            a,b = [records[(arm,seed,recipe)] for arm in ARMS]
            for key in ('starting_checkpoint_sha256','initial_weights_sha256','prefix_digest','teacher_head_digest',
                'base_order_sha256','base_masks_sha256','extra_uniforms_sha256','extra_indices_sha256','extra_masks_sha256',
                'updates','epochs_completed','parent_selection'):
                if a[key] != b[key]:raise ValueError('Paired head condition differs '+key)
    if require_complete:
        complete = read(RUN/'TRAINING_COMPLETE.json')
        if complete['protocol_sha256'] != psha or len(complete['jobs']) != 12:raise ValueError('All12fits required')
        for path,digest in complete['jobs'].items():
            if sha(ROOT/path) != digest:raise ValueError('Changed training receipt')
        if sha(RUN/'MODEL_SELECTION.json') != complete['model_selection_sha256'] or read(RUN/'MODEL_SELECTION.json')['selection'] != arm_selection(records):
            raise ValueError('Changed common selection')
    return cfg,records


def complete_training():
    absent([RUN/'TRAINING_COMPLETE.json',RUN/'MODEL_SELECTION.json'])
    _,records = training_state(False)
    write(RUN/'MODEL_SELECTION.json',{'schema':'v29-head-selection-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'selection':arm_selection(records),
        'chosen_before_calibration_and_diagnostics':True})
    write(RUN/'TRAINING_COMPLETE.json',{'schema':'v29-head-training-complete-1','created_utc':now(),
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),
        'jobs':{relative(job_folder(a,s,r)/'train_results.json'):sha(job_folder(a,s,r)/'train_results.json') for a,s,r in records},
        'model_selection_sha256':sha(RUN/'MODEL_SELECTION.json'),'all_fits_before_calibration':True,
        'frozen_prefix_and_teacher_verified':True})
