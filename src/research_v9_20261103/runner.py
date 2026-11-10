"""Versioned five-whys repair experiment; all fitting is explicit and one-shot."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import pickle
import platform
from time import time, perf_counter
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .modeling import Bundle, Network, Features, CLASSES, diagonal_precision, load_checked
from src.review_policy_v9_20261103.calibration import nll64, fit_temperature64, temperature_scale64
from src.research_v8_20261103.runner import basic_metrics as old_metrics, score_metrics, risk_at_coverage

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'experiments/http_v9_20261103'
MODELS=ROOT/'models/http_v9_20261103'
DATA=ROOT/'data/releases/http_v9_20261103'
ROLES=('fit','selection','calibration','evaluation')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def role_path(role):
    release=read(DATA/'RELEASE_MANIFEST.json')
    if role=='fit_weak':
        entry=release.get('auxiliary_fit',release.get('weak_fit'))
        if entry is None:raise KeyError('Release needs auxiliary_fit path/hash')
    else:entry=release['roles'][role]
    return ROOT/entry['path']


def load_rows(role,include_weak=True):
    with role_path(role).open(encoding='utf-8') as f:rows=[json.loads(s) for s in f if s.strip()]
    if role=='fit' and include_weak:
        with role_path('fit_weak').open(encoding='utf-8') as f:rows.extend(json.loads(s) for s in f if s.strip())
    for row in rows:
        if row['label']=='cmdi':row['label']='command_injection'
        if row['label']=='traversal':row['label']='path_traversal'
        if row['label'] not in CLASSES:raise ValueError('Unknown class')
    return rows


def input_text(row):
    if row.get('input_unit')=='payload':
        value={'input_unit':'payload','payload':row['payload']}
    else:value={k:row[k] for k in ('method','url','body')}
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))


def arrays(rows):
    return [input_text(r) for r in rows],np.array([CLASSES.index(r['label']) for r in rows])


def basic_metrics(y,p):
    p=np.asarray(p,dtype=np.float64)
    value=old_metrics(y,p);value['nll']=nll64(y,p)
    return value


def source_paths():
    files=list(Path(__file__).parent.glob('*.py'))
    files+=list((ROOT/'src/review_policy_v9_20261103').glob('*.py'))
    files += [ROOT/'src/research_v8_20261103/modeling.py',ROOT/'src/research_v8_20261103/runner.py']
    return sorted(set(files))


def prepare():
    assert not (RUN/'PROTOCOL.json').exists(),'Preserve prior protocol'
    release=read(DATA/'RELEASE_MANIFEST.json')
    protocol={
        'schema':'http-v9-five-whys-protocol-1','created_unix':time(),'status':'pre_fit',
        'classes':CLASSES,'data':DATA.relative_to(ROOT).as_posix(),
        'release_lock':(DATA/'RELEASE_MANIFEST.json').relative_to(ROOT).as_posix(),
        'release_lock_sha256':sha(DATA/'RELEASE_MANIFEST.json'),
        'implementation_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in source_paths()},
        'design_sha256':sha(RUN/'DESIGN_BEFORE_FIT_RU.txt'),
        'roles':list(ROLES),'auxiliary':'Explicit payload-only weak examples in fit only, no fabricated HTTP',
        'feature_fields':['method','url','body'],
        'representation':{'value_features':34000,'path_features':6000,'value_weight':1.,'path_weight':.15,'method_weight':.025,'global_L2_after_union':False},
        'matched_models':['sparse_LR','deterministic_sparse_MLP','same_weights_MC_dropout'],
        'budget':{'seeds':[17,42,73],'hidden':64,'dropout':.1,'epochs':18,'patience':4,'batch_size':512,'lr':.001,'weight_decay':1e-5,'C':[1.,10.],'threads':4},
        'weights':{'http':'sqrt(N_HTTP/(5*n_HTTP_class))','weak_multiplier':.25,'normalization':'global mean one','common_across_models':True},
        'selection':'HTTP selection macroF1, then common-float64 NLL; no seed selection',
        'calibration':'HTTP calibration only, one float64 temperature per predictive mean; threshold higher quantile q80',
        'posterior':{'draws':64,'sensitivity':128,'bank_seed':7151,'MI_is_error_probability':False},
        'ablations':['A0 cached frozen V8 LR','A1 fields+HTTP only+unweighted','A2 fields+HTTP+weak+unweighted','A3 same as A2+sqrt class weighting (primary LR)'],
        'evaluation':'Preserved already-open HTTP evaluation, then fixed already-open external2060; not a new closed app test',
        'human_exclusions':'Retain existing exclusion decisions and weak-value/family admission audit',
        'scope':'Local research, published source candidates; no production or redistribution admission',
    }
    write(RUN/'PROTOCOL.json',protocol)
    print('V9_PROTOCOL_LOCKED',sha(RUN/'PROTOCOL.json'),flush=True)


def train_network(x,y,xs,ys,sample_weight,seed,protocol):
    cfg=protocol['budget'];model=Network.initialize(x.shape[1],cfg['hidden'],cfg['dropout'],seed)
    rng=np.random.default_rng(seed+1000)
    first=[np.zeros_like(w) for w in model.weights];second=[np.zeros_like(w) for w in model.weights]
    step=0;best=(float('inf'),float('inf'));best_weights=None;best_epoch=0;stale=0;history=[];started=perf_counter()
    for epoch in range(cfg['epochs']):
        order=rng.permutation(len(y));losses=[]
        for start in range(0,len(y),cfg['batch_size']):
            ix=order[start:start+cfg['batch_size']]
            mask=(rng.random((len(ix),cfg['hidden']))>=cfg['dropout']).astype(np.float32)/(1-cfg['dropout'])
            loss,grads=model.loss_gradient(x[ix],y[ix],mask,cfg['weight_decay'],sample_weight=sample_weight[ix])
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads):raise ArithmeticError('Nonfinite training state')
            step+=1
            for i,g in enumerate(grads):
                first[i]*=.9;first[i]+=.1*g;second[i]*=.999;second[i]+=.001*g*g
                model.weights[i]-=cfg['lr']*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
            losses.append(loss)
        p=model.predict_proba(xs)
        key=(-float(f1_score(ys,p.argmax(axis=1),labels=range(5),average='macro',zero_division=0)),nll64(ys,p))
        history.append({'epoch':epoch+1,'fit_loss':float(np.mean(losses)),'selection_macro_f1':-key[0],'selection_nll64':key[1]})
        if key<best:
            best=key;best_weights=[w.copy() for w in model.weights];best_epoch=epoch+1;stale=0
        else:stale+=1
        print('V9_MLP',seed,epoch+1,'F1',round(-key[0],6),'NLL64',round(key[1],6),flush=True)
        if stale>=cfg['patience']:break
    model.weights=best_weights
    return model,{'seed':seed,'selected_epoch':best_epoch,'selection_macro_f1':-best[0],'selection_nll64':best[1],'wall_seconds':perf_counter()-started,'epochs':history}


def fit_lr(x,y,xs,ys,weights,name,budget):
    candidates=[];best=None
    for c in budget['C']:
        begin=perf_counter();model=LogisticRegression(C=c,max_iter=400,tol=1e-4,solver='lbfgs',random_state=17)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(x,y,sample_weight=weights)
        p=model.predict_proba(xs)
        record={'C':c,'selection_macro_f1':float(f1_score(ys,p.argmax(axis=1),labels=range(5),average='macro',zero_division=0)),
                'selection_nll64':nll64(ys,p),'wall_seconds':perf_counter()-begin,'warnings':[str(w.message) for w in caught],'n_iter':model.n_iter_.tolist()}
        key=(-record['selection_macro_f1'],record['selection_nll64'],c)
        candidates.append(record)
        if best is None or key<best[0]:best=(key,model,c)
        print('V9_LR',name,record,flush=True)
    return best[1],best[2],candidates


def fit():
    assert not (RUN/'FIT_STARTED.json').exists() and not (MODELS/'MODEL_LOCK.json').exists(),'Preserve started fit'
    protocol=read(RUN/'PROTOCOL.json');admission=read(RUN/'FIT_ADMISSION.json')
    assert admission['allowed'] is True and admission['protocol_sha256']==sha(RUN/'PROTOCOL.json')
    assert sha(DATA/'RELEASE_MANIFEST.json')==protocol['release_lock_sha256']
    for relative,digest in protocol['implementation_sha256'].items():assert sha(ROOT/relative)==digest,relative
    hashes={r:sha(role_path(r)) for r in (*ROLES,'fit_weak')}
    assert hashes==admission['role_sha256'],'Data bytes changed after admission'
    write(RUN/'FIT_STARTED.json',{'started_unix':time(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),'role_sha256':hashes})
    begin=perf_counter();fit_http=load_rows('fit',False);fit_rows=load_rows('fit');selection=load_rows('selection');cal=load_rows('calibration')
    tx,y=arrays(fit_rows);ts,ys=arrays(selection);tc,yc=arrays(cal)
    print('V9_FITTING_FIELD_FEATURES',len(fit_http),'HTTP',len(fit_rows)-len(fit_http),'WEAK',flush=True)
    features=Features();x,_=features.fit_transform(tx);xs,_=features.transform(ts);xc,_=features.transform(tc)
    counts=Counter(r['label'] for r in fit_http)
    class_weights={c:float(np.sqrt(len(fit_http)/(5*counts[c]))) for c in CLASSES}
    weights=np.array([class_weights[r['label']]*(.25 if r.get('input_unit')=='payload' else 1.) for r in fit_rows],dtype=np.float64)
    weights/=weights.mean()
    write(RUN/'TRAINING_WEIGHTS.json',{'class_weights_before_normalization':class_weights,'weak_multiplier':.25,'mean':float(weights.mean()),'min':float(weights.min()),'max':float(weights.max()),'sum':float(weights.sum()),'http_n':len(fit_http),'weak_n':len(fit_rows)-len(fit_http)})
    strong,c,lr_history=fit_lr(x,y,xs,ys,weights,'A3_weighted',protocol['budget'])
    a2,_,a2_history=fit_lr(x,y,xs,ys,None,'A2_mixed_unweighted',protocol['budget'])
    # A1: same field extraction, vocabulary/IDF fit on HTTP only.
    print('V9_A1_HTTP_ONLY_FEATURES',flush=True)
    features_http=Features();xh,_=features_http.fit_transform(tx[:len(fit_http)]);xhs,_=features_http.transform(ts);xhc,_=features_http.transform(tc)
    a1,_,a1_history=fit_lr(xh,y[:len(fit_http)],xhs,ys,None,'A1_HTTP_only',protocol['budget'])
    del xh,xhs
    ablations={'field_http_only':{'features':features_http,'model':a1},'field_weak_unweighted':{'features':features,'model':a2}}
    ablation_calibration={}
    for name,item in ablations.items():
        matrix=xhc if name=='field_http_only' else xc
        p=item['model'].predict_proba(matrix);fitted=fit_temperature64(p,yc)
        item['temperature']=fitted['temperature'];cp=temperature_scale64(p,item['temperature'])
        item['threshold_msp']=float(np.quantile(1-cp.max(axis=1),.8,method='higher'))
        ablation_calibration[name]={**fitted,'thresholds':{'msp':item['threshold_msp']}}
    with (MODELS/'ablations.pkl').open('xb') as f:pickle.dump(ablations,f,pickle.HIGHEST_PROTOCOL)
    del xhc
    networks={};network_history={}
    for seed in protocol['budget']['seeds']:
        network,history=train_network(x,y,xs,ys,weights,seed,protocol)
        networks[seed]=network;network_history[str(seed)]=history
        write(RUN/f'selection_seed_{seed}.json',history)
    bundle=Bundle(features,strong,networks,strong,{}, {},{'payload_only':False,'input_unit':'http_with_explicit_weak_payload_training','protocol_sha256':sha(RUN/'PROTOCOL.json'),'role_sha256':hashes,'classes':CLASSES,'source_candidate':True})
    probability=strong.predict_proba(x)
    bundle.weight_precision,bundle.bias_precision=diagonal_precision(x,probability,c,sample_weight=weights)
    calibration={}
    tasks=[('strong',17),('sparse',17),('laplace',17)]+[(h,s) for s in networks for h in ('map','bayesian')]
    for head,seed in tasks:
        key=head if head in ('strong','sparse','laplace') else f'{head}_{seed}'
        result=bundle.predict_matrix(xc,head=head,seed=seed,draws=64)
        fitted=fit_temperature64(result['raw_probability'],yc)
        bundle.temperatures[key]=fitted['temperature'];p=temperature_scale64(result['raw_probability'],fitted['temperature'])
        thresholds={'msp':float(np.quantile(1-p.max(axis=1),.8,method='higher'))}
        if result['mutual_information'] is not None:thresholds['mi']=float(np.quantile(result['mutual_information'],.8,method='higher'))
        bundle.thresholds[key]=thresholds;calibration[key]={**fitted,'thresholds':thresholds}
    bundle.metadata.update(calibration=calibration,class_weights=class_weights)
    with (MODELS/'bundle.pkl').open('xb') as f:pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
    write(RUN/'CALIBRATION.json',{'heads':calibration,'ablations':ablation_calibration})
    write(RUN/'SELECTION.json',{'primary_lr':lr_history,'A2_lr':a2_history,'A1_lr':a1_history,'networks':network_history})
    write(RUN/'FIT_SUMMARY.json',{'wall_seconds':perf_counter()-begin,'http_fit':len(fit_http),'weak_fit':len(fit_rows)-len(fit_http),'feature_dimension':x.shape[1],'protocol_sha256':sha(RUN/'PROTOCOL.json'),
                                 'environment':{'python':platform.python_version(),'platform':platform.platform(),'threads':4}})
    lock={'schema':'http-v9-model-lock-1','locked_unix':time(),'protocol_sha256':sha(RUN/'PROTOCOL.json'),'role_sha256':hashes,
          'fit_admission_sha256':sha(RUN/'FIT_ADMISSION.json'),'source_files':protocol['implementation_sha256'],
          'files':{n:sha(MODELS/n) for n in ('bundle.pkl','ablations.pkl')},'thresholds':bundle.thresholds,'temperatures':bundle.temperatures,
          'ablation_calibration':ablation_calibration,
          'evaluation_labels_read':False,'scope':'open_weakly_augmented_repair_research_not_production'}
    write(MODELS/'MODEL_LOCK.json',lock)
    print('V9_MODEL_LOCKED',sha(MODELS/'MODEL_LOCK.json'),flush=True)


def paired_f1(y,pa,pb,group_index,seed=919):
    n_groups=int(group_index.max())+1;rng=np.random.default_rng(seed)
    def score(pred,w):
        cm=np.bincount(y*5+pred,weights=w,minlength=25).reshape(5,5);den=cm.sum(axis=0)+cm.sum(axis=1)
        return float(np.divide(2*np.diag(cm),den,out=np.zeros(5),where=den>0).mean())
    delta=[]
    for _ in range(200):
        gw=np.bincount(rng.integers(0,n_groups,n_groups),minlength=n_groups);w=gw[group_index]
        delta.append(score(pb,w)-score(pa,w))
    return {'macro_f1_delta':score(pb,np.ones(len(y)))-score(pa,np.ones(len(y))),
            'ci95':np.quantile(delta,[.025,.975]).tolist(),'draws':200,'limit':'heuristic groups, not independent applications'}


def evaluate():
    assert not (RUN/'EVALUATION_STARTED.json').exists(),'Preserve started evaluation'
    bundle=load_checked(MODELS);lock=read(MODELS/'MODEL_LOCK.json')
    for role,digest in lock['role_sha256'].items():assert sha(role_path(role))==digest,role
    write(RUN/'EVALUATION_STARTED.json',{'started_unix':time(),'model_lock_sha256':sha(MODELS/'MODEL_LOCK.json')})
    # Source contains public labels; they are not used by the inference path.
    with role_path('evaluation').open(encoding='utf-8') as f:source=[json.loads(s) for s in f if s.strip()]
    inputs=[input_text(r) for r in source];ids=[r['id'] for r in source]
    matrix,_=bundle.features.transform(inputs)
    saved={};results={};tasks=[('strong',17),('sparse',17),('laplace',17)]+[(h,s) for s in (17,42,73) for h in ('map','bayesian')]
    for head,seed in tasks:
        key=head if head in ('strong','sparse','laplace') else f'{head}_{seed}'
        result=bundle.predict_matrix(matrix,head=head,seed=seed,draws=64);results[key]=result
        saved[key+'_p']=result['probability'];saved[key+'_raw_p']=result['raw_probability']
        if result['mutual_information'] is not None:saved[key+'_mi']=result['mutual_information']
        print('V9_PREDICTED',key,len(ids),flush=True)
    with (MODELS/'ablations.pkl').open('rb') as f:ablations=pickle.load(f)
    for name,item in ablations.items():
        mx=matrix if name=='field_weak_unweighted' else item['features'].transform(inputs)[0]
        raw=item['model'].predict_proba(mx);p=temperature_scale64(raw,item['temperature'])
        saved[name+'_p']=p;saved[name+'_raw_p']=raw
        results[name]={'probability':p,'raw_probability':raw,'mutual_information':None}
    sensitivity=bundle.predict_matrix(matrix,head='bayesian',seed=17,draws=128)
    saved['bayesian_17_128_p']=sensitivity['probability'];saved['bayesian_17_128_mi']=sensitivity['mutual_information']
    with (RUN/'PREDICTIONS_SEALED.npz').open('xb') as f:np.savez_compressed(f,**saved)
    write(RUN/'PREDICTION_SEAL.json',{'sealed_unix':time(),'prediction_sha256':sha(RUN/'PREDICTIONS_SEALED.npz'),'model_lock_sha256':sha(MODELS/'MODEL_LOCK.json'),'n':len(ids),'labels_used_for_prediction':False,'public_labels_present_in_same_jsonl':True})
    write(RUN/'EVALUATION_INDEX.json',{'ids':ids,'class_order':CLASSES})
    y=np.array([CLASSES.index(r['label']) for r in source]);groups,gi=np.unique([r['group_id'] for r in source],return_inverse=True)
    report={'schema':'http-v9-open-evaluation-1','n':len(y),'groups':len(groups),'class_order':CLASSES,'heads':{},'paired_comparisons':{},'scope':'open HTTP evaluation; weak payload fit does not create gold or a closed application test'}
    for key,result in results.items():
        p=result['probability'];th=({'msp':ablations[key]['threshold_msp']} if key in ablations else bundle.thresholds[key])
        item={'calibrated':basic_metrics(y,p),'raw':basic_metrics(y,result['raw_probability']),'msp':score_metrics(y,p,1-p.max(axis=1),th['msp'])}
        if result['mutual_information'] is not None:item['mi']=score_metrics(y,p,result['mutual_information'],th['mi'])
        report['heads'][key]=item
    for a,b in [('strong','laplace')]+[(f'map_{s}',f'bayesian_{s}') for s in (17,42,73)]+[('field_http_only','field_weak_unweighted'),('field_weak_unweighted','strong')]:
        report['paired_comparisons'][b+'_minus_'+a]=paired_f1(y,saved[a+'_p'].argmax(axis=1),saved[b+'_p'].argmax(axis=1),gi)
    report['draw_sensitivity_seed17']={'mean_abs_probability_delta':float(np.mean(np.abs(saved['bayesian_17_p']-sensitivity['probability']))),
                                       'label_changes':int((saved['bayesian_17_p'].argmax(axis=1)!=sensitivity['probability'].argmax(axis=1)).sum())}
    with (RUN/'EVALUATION_NUMERIC.npz').open('xb') as f:np.savez_compressed(f,labels=y,group_index=gi,**saved)
    write(RUN/'RESULTS.json',report)
    # Deterministic cross-source/method sampling, separate from the model-selection task.
    strata={}
    for row in load_rows('calibration'):
        key=(row['parent_release'],row['method']);strata.setdefault(key,[]).append(row)
    sample=[]
    for i in range(120):
        for key in sorted(strata):
            if i<len(strata[key]):sample.append(strata[key][i])
            if len(sample)>=120:break
        if len(sample)>=120:break
    timing={}
    for head in ('strong','map','bayesian','laplace'):
        for row in sample[:5]:bundle.predict([input_text(row)],head=head,seed=17)
        ms=[]
        for row in sample:
            begin=perf_counter();bundle.predict([input_text(row)],head=head,seed=17);ms.append((perf_counter()-begin)*1000)
        timing[head]={'n':len(ms),'median_ms':float(np.median(ms)),'p95_ms':float(np.quantile(ms,.95))}
    write(RUN/'RUNTIME.json',{'scope':'Warm raw serialization + field/query/form/JSON parsing + TFIDF + inference; excludes validation, HTTP, storage and queue','heads':timing,'threads':4,'sources_methods':{str(k):len(v) for k,v in strata.items()}})
    write(RUN/'EVALUATION_COMPLETE.json',{'completed_unix':time(),'results_sha256':sha(RUN/'RESULTS.json'),'numeric_sha256':sha(RUN/'EVALUATION_NUMERIC.npz'),'prediction_seal_sha256':sha(RUN/'PREDICTION_SEAL.json'),'runtime_sha256':sha(RUN/'RUNTIME.json'),'post_evaluation_fit_or_threshold_tuning':False})
    print('V9_EVALUATION_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','fit','evaluate'));args=parser.parse_args()
    for p in (RUN,MODELS,DATA):
        if not p.is_dir() or p.is_symlink() or p.is_junction():raise ValueError('Physical version directories required')
    with threadpool_limits(limits=4):{'prepare':prepare,'fit':fit,'evaluate':evaluate}[args.stage]()


if __name__=='__main__':main()
