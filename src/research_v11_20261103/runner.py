"""One-shot, versioned short-value repair with pre-fit locks and sealed outputs."""
import argparse,json,pickle,platform
from pathlib import Path
from time import time,perf_counter
from collections import Counter
import numpy as np
from sklearn.metrics import f1_score,classification_report,confusion_matrix
from threadpoolctl import threadpool_limits
from src.research_v9_20261103 import runner as prior
from src.research_v9_20261103.modeling import load_checked as parent_load
from src.research_v10_20261103.weights import weights_for
from src.review_policy_v9_20261103.calibration import nll64,fit_temperature64,temperature_scale64
from .modeling import Features,Network,Bundle,CLASSES,diagonal_precision,load_checked

ROOT=prior.ROOT;RUN=ROOT/'experiments/v11_six_stages_20261103'
MODEL=ROOT/'models/http_v11_20261103';AUDIT=ROOT/'audits/v11_six_stages_20261103'
BASE=ROOT/'models/http_v9_20261103';sha=prior.sha;read=prior.read;write=prior.write
TASKS=[('strong',17),('sparse',17),('laplace',17)]+[(h,s) for s in (17,42,73) for h in ('map','bayesian')]+[('ensemble',17)]
def key_for(h,s):return h if h in ('strong','sparse','laplace','ensemble') else f'{h}_{s}'

def snapshot():
    before=read(ROOT/'audits/v10_fpr_uncertainty_20261103/BEFORE.json')['files']
    paths=set(before)
    for directory in ('src/research_v10_20261103','models/http_weight_control_v10_20261103','experiments/v10_fpr_uncertainty_20261103'):
        for p in (ROOT/directory).iterdir():
            if p.is_file() and not p.is_symlink():paths.add(p.relative_to(ROOT).as_posix())
    paths.update(['thesis/thesis_ru.tex','thesis/thesis_en.tex'])
    write(AUDIT/'BEFORE.json',{'created_unix':time(),'files':{p:sha(ROOT/p) for p in sorted(paths)},'prior_snapshots_preserved':True})

def freeze():
    files=set(Path(__file__).parent.glob('*.py'))
    files.update(ROOT/p for p in read(BASE/'MODEL_LOCK.json')['source_files'])
    files.add(ROOT/'src/research_v10_20261103/weights.py')
    protocol={'schema':'v11-six-stages-1','created_unix':time(),
        'scope':'Open development repair on previously admitted R2 HTTP + weak payload; passive held-source fixture test after model/policy lock',
        'questions':['Do appended single-character channels reduce the measured blind spot?','Does MC MI rank errors better than MSP and an independent point ensemble?','How does the frozen model behave on new application fixtures?'],
        'base_model_lock_sha256':sha(BASE/'MODEL_LOCK.json'),
        'baseline_C2_lock_sha256':sha(ROOT/'models/http_weight_control_v10_20261103/MODEL_LOCK.json'),
        'role_sha256':{r:sha(prior.role_path(r)) for r in ('fit','selection','calibration','evaluation','fit_weak')},
        'release_sha256':sha(ROOT/'data/releases/http_v9_20261103/RELEASE_MANIFEST.json'),
        'preinference_plans':{p:sha(ROOT/p) for p in (
            'experiments/robustness_v11_20261103/PLAN_BEFORE_INFERENCE.json',
            'experiments/robustness_v11_20261103/PLAN_LOCK.json',
            'experiments/uncertainty_v11_20261103/PLAN_BEFORE_INFERENCE.json',
            'experiments/uncertainty_v11_20261103/PLAN_LOCK.json',
            'experiments/external_v11_20261103/PREDECLARATION.json',
            'experiments/external_v11_20261103/PREDECLARATION_LOCK.json',
            'experiments/external_v11_20261103/FETCH_PLAN.json',
            'data/sources/v11_request_cases_20261103/SOURCE_METADATA.json')},
        'implementation_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)},
        'feature_fields':['method','url','body'],'feature_delta':{'parent':'unchanged fitted V9 prefix; no vocabulary or IDF refit','single_char_bins':384,'single_char_L2_weight':.35,'structural_flags':20,'structural_L2_weight':.10,'Unicode_collisions':'CRC32 modulo256 for nonASCII; explicitly lossy'},
        'paired_initialization':'Original parent W,b,V,c exactly preserved for each seed; appended W uses seed+110000',
        'capacity_limit':'Appending404 columns adds25856 MLP input parameters and2020 LR coefficients; this is an additive representation intervention, not a parameter-count-matched architectural claim',
        'budget':{'seeds':[17,42,73],'hidden':64,'dropout':.1,'epochs':18,'patience':4,'batch_size':512,'lr':.001,'weight_decay':1e-5,'C':[1.,10.],'threads':4},
        'weights':{'class_exponent':.25,'weak_multiplier':.25,'mean':1.,'same_for_all_heads':True},
        'selection':'Original HTTP selection macroF1 then float64 NLL; all seeds reported, seed17 primary; no choice on evaluation or fresh fixture content',
        'calibration':'Original HTTP calibration only; own positive float64 T per predictive mean; own higher-quantile q80 MSP and raw MI/JS',
        'ensemble':'Mean of three independently initialized dropout-trained point predictions (dropout disabled at inference), seeds17/42/73; JS is not Bayesian MI',
        'ordinary_model':'Deterministic inference of the same dropout-trained compact network; MC adds posterior mask averaging',
        'posterior':{'draws':64,'bank_seed':7151,'method':'MC dropout approximate posterior; independent-coordinate LR Laplace auxiliary comparison'},
        'stage3':'Predeclared guarded offline parsing transformations; no HTTP sent to any application',
        'stage4':'Metadata predeclared before fit; fresh source/test content unopened until all models, temperatures, thresholds locked; expectations from tests are not observed application behavior or human gold',
        'stage6':{'primary_model':'bayesian_17','review':'frozen calibrated MSP primary; MI separately displayed, not claimed probability of error','scope':'educational shadow prototype; no blocking'},
        'research_goals_not_production':{'short_single_char_coverage':1.,'prefix_bit_identical':True,'internal_MC17_false_alarm_max':38,'internal_MC17_F1_drop_max_vs_C2':.01,'internal_MC17_extra_misses_max_vs_C2':20},
        'open_excluded_class_followup':'Separately freeze a CMDi-excluded fit, vocabulary, group exclusion and calibration protocol; use already-open evaluation for an explicit open leave-class-out experiment, never claim it a fresh closed unknown-class test',
        'unknown_class':'Requires a separate fit with excluded class and associated groups absent from fit/selection/calibration; scoring an already-trained class does not qualify',
        'not_claimed':['Independent second annotator','Production operating limits','Guaranteed Bayesian advantage','Observed attack success from static test fixtures','Universal transfer']}
    write(RUN/'PROTOCOL.json',protocol)
    write(RUN/'FIT_ADMISSION.json',{'created_unix':time(),'allowed':True,'protocol_sha256':sha(RUN/'PROTOCOL.json'),
        'role_sha256':protocol['role_sha256'],'data_changes':False,'new_stage2_cases_in_fit':False,
        'labels':'Previously admitted source-candidate HTTP and explicit weak payload; no promotion to independent gold'})
    print('V11_PROTOCOL_LOCKED',sha(RUN/'PROTOCOL.json'),flush=True)

def check():
    cfg=read(RUN/'PROTOCOL.json')
    assert sha(BASE/'MODEL_LOCK.json')==cfg['base_model_lock_sha256']
    for p,h in cfg['implementation_sha256'].items():assert sha(ROOT/p)==h,p
    for r,h in cfg['role_sha256'].items():assert sha(prior.role_path(r))==h,r
    for p,h in cfg['preinference_plans'].items():assert sha(ROOT/p)==h,p
    assert read(RUN/'FIT_ADMISSION.json')['protocol_sha256']==sha(RUN/'PROTOCOL.json')
    return cfg

def train(x,y,xs,ys,weights,seed,cfg,parent_dim):
    model=Network.paired_initialize(x.shape[1],parent_dim,64,.1,seed);rng=np.random.default_rng(seed+1000)
    first=[np.zeros_like(w) for w in model.weights];second=[np.zeros_like(w) for w in model.weights]
    step=0;best=(float('inf'),float('inf'));saved=None;stale=0;history=[];started=perf_counter()
    for epoch in range(cfg['epochs']):
        order=rng.permutation(len(y));losses=[]
        for start in range(0,len(y),512):
            ix=order[start:start+512];mask=(rng.random((len(ix),64))>=.1).astype(np.float32)/.9
            loss,grads=model.loss_gradient(x[ix],y[ix],mask,1e-5,weights[ix]);step+=1
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads):raise ArithmeticError('Nonfinite V11 fit')
            for i,g in enumerate(grads):
                first[i]*=.9;first[i]+=.1*g;second[i]*=.999;second[i]+=.001*g*g
                model.weights[i]-=.001*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
            losses.append(loss)
        p=model.predict_proba(xs);key=(-float(f1_score(ys,p.argmax(1),labels=range(5),average='macro',zero_division=0)),nll64(ys,p))
        history.append({'epoch':epoch+1,'stable_regularized_CE':float(np.mean(losses)),'macro_f1':-key[0],'nll64':key[1]})
        if key<best:best=key;saved=[w.copy() for w in model.weights];selected=epoch+1;stale=0
        else:stale+=1
        print('V11_MLP',seed,epoch+1,'F1',round(-key[0],6),'NLL',round(key[1],6),flush=True)
        if stale>=cfg['patience']:break
    model.weights=saved
    return model,{'seed':seed,'selected_epoch':selected,'wall_seconds':perf_counter()-started,'history':history}

def save_npz(path,values):
    with path.open('xb') as f:np.savez_compressed(f,**values)

def infer_save(bundle,matrix,rows,role,labels=None):
    saved={'ids':np.asarray([r['id'] for r in rows])};metrics={}
    groups=[str(r.get('group_id',r.get('source',r.get('parent_release','unknown')))) for r in rows]
    _,saved['group_index']=np.unique(groups,return_inverse=True)
    if labels is not None:saved['labels']=np.asarray(labels)
    for head,seed in TASKS:
        key=key_for(head,seed);r=bundle.predict_matrix(matrix,head,seed,64)
        saved[key+'_p']=r['probability'];saved[key+'_raw_p']=r['raw_probability']
        if r['mutual_information'] is not None:saved[key+'_mi']=r['mutual_information']
        if labels is not None:
            y=np.asarray(labels);p=r['probability'];pred=p.argmax(1)
            item={'calibrated':prior.basic_metrics(y,p),'raw':prior.basic_metrics(y,r['raw_probability']),
                'macro_f1_supported_classes':float(f1_score(y,pred,labels=np.unique(y),average='macro',zero_division=0)),
                'confusion_matrix':confusion_matrix(y,pred,labels=range(5)).tolist(),
                'per_class':classification_report(y,pred,labels=range(5),target_names=CLASSES,output_dict=True,zero_division=0),
                'msp':prior.score_metrics(y,p,1-p.max(1),bundle.thresholds[key]['msp'])}
            if r['mutual_information'] is not None:item['mi_or_JS']=prior.score_metrics(y,p,r['mutual_information'],bundle.thresholds[key]['mi'])
            metrics[key]=item
        print('V11_PREDICTED',role,key,len(rows),flush=True)
    save_npz(RUN/f'{role}_NUMERIC.npz',saved)
    write(RUN/f'{role}_INDEX.json',{'ids':[r['id'] for r in rows],'groups':groups,'sources':[r.get('parent_release',r.get('source','unknown')) for r in rows],'class_order':CLASSES})
    return metrics

def fit():
    cfg=check();assert not (RUN/'FIT_STARTED.json').exists(),'Preserve attempt; no silent refit'
    write(RUN/'FIT_STARTED.json',{'created_unix':time(),'protocol_sha256':sha(RUN/'PROTOCOL.json')})
    begin=perf_counter();base=parent_load(BASE)
    http=prior.load_rows('fit',False);rows=prior.load_rows('fit');selection=prior.load_rows('selection');cal=prior.load_rows('calibration')
    tx,y=prior.arrays(rows);ts,ys=prior.arrays(selection);tc,yc=prior.arrays(cal)
    features=Features(base.features);x,_=features.fit_transform(tx);xs,_=features.transform(ts);xc,_=features.transform(tc)
    parent,_=base.features.transform(ts[:400]);assert (xs[:400,:features.parent_dimension]!=parent).nnz==0
    weights,factors=weights_for(rows,len(http),.25)
    write(RUN/'TRAINING_WEIGHTS.json',{'class_factors':factors,'weak_multiplier':.25,'mean':float(weights.mean()),'sum':float(weights.sum())})
    lr,c,lrhist=prior.fit_lr(x,y,xs,ys,weights,'V11',cfg['budget'])
    with (MODEL/'LR_CHECKPOINT.pkl').open('xb') as f:pickle.dump(lr,f,pickle.HIGHEST_PROTOCOL)
    networks={};history={}
    for seed in cfg['budget']['seeds']:
        network,hist=train(x,y,xs,ys,weights,seed,cfg['budget'],features.parent_dimension)
        networks[seed]=network;history[str(seed)]=hist;write(RUN/f'SELECTION_{seed}.json',hist)
        with (MODEL/f'NETWORK_{seed}_CHECKPOINT.pkl').open('xb') as f:pickle.dump(network,f,pickle.HIGHEST_PROTOCOL)
    bundle=Bundle(features,lr,networks,lr,{}, {},{'protocol_sha256':sha(RUN/'PROTOCOL.json'),'classes':CLASSES,'payload_only':False,'source_candidate':True,'class_exponent':.25,'weak_multiplier':.25})
    bundle.weight_precision,bundle.bias_precision=diagonal_precision(x,lr.predict_proba(x),c,weights)
    calibration={}
    for head,seed in TASKS:
        key=key_for(head,seed);r=bundle.predict_matrix(xc,head,seed,64)
        fitted=fit_temperature64(r['raw_probability'],yc);bundle.temperatures[key]=fitted['temperature']
        p=temperature_scale64(r['raw_probability'],fitted['temperature']);thresholds={'msp':float(np.quantile(1-p.max(1),.8,method='higher'))}
        if r['mutual_information'] is not None:thresholds['mi']=float(np.quantile(r['mutual_information'],.8,method='higher'))
        bundle.thresholds[key]=thresholds;calibration[key]={**fitted,'thresholds':thresholds}
        print('V11_CALIBRATED',key,flush=True)
    write(RUN/'CALIBRATION.json',{'heads':calibration})
    write(RUN/'SELECTION.json',{'LR':lrhist,'networks':history})
    bundle.metadata['calibration']=calibration
    with (MODEL/'bundle.pkl').open('xb') as f:pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
    write(RUN/'FIT_SUMMARY.json',{'wall_seconds':perf_counter()-begin,'http_fit':len(http),'weak_fit':len(rows)-len(http),'feature_dimension':x.shape[1],'parent_dimension':features.parent_dimension,'parent_vocabulary_refitted':False,
        'environment':{'python':platform.python_version(),'platform':platform.platform(),'threads':4}})
    files=['bundle.pkl','LR_CHECKPOINT.pkl']+[f'NETWORK_{s}_CHECKPOINT.pkl' for s in networks]
    write(MODEL/'MODEL_LOCK.json',{'schema':'v11-model-lock-1','locked_unix':time(),'protocol_path':RUN.relative_to(ROOT).as_posix()+'/PROTOCOL.json',
        'protocol_sha256':sha(RUN/'PROTOCOL.json'),'role_sha256':cfg['role_sha256'],'source_files':cfg['implementation_sha256'],
        'files':{n:sha(MODEL/n) for n in files},'thresholds':bundle.thresholds,'temperatures':bundle.temperatures,
        'calibration_sha256':sha(RUN/'CALIBRATION.json'),'future_source_content_opened':False,'posthoc_open_training_study':True})
    print('V11_MODEL_AND_POLICY_LOCKED',sha(MODEL/'MODEL_LOCK.json'),flush=True)
    infer_save(bundle,xc,cal,'calibration',yc)
    infer_save(bundle,xs,selection,'selection',ys)
    write(RUN/'FIT_COMPLETE.json',{'created_unix':time(),'model_lock_sha256':sha(MODEL/'MODEL_LOCK.json')})

def evaluate():
    check();assert not (RUN/'EVALUATION_STARTED.json').exists(),'Preserve evaluation attempt'
    bundle=load_checked(MODEL);write(RUN/'EVALUATION_STARTED.json',{'created_unix':time(),'model_lock_sha256':sha(MODEL/'MODEL_LOCK.json')})
    results={}
    for role in ('internal','external'):
        path=prior.role_path('evaluation') if role=='internal' else ROOT/'experiments/http_diagnostic_v7_20261103/inputs.jsonl'
        with path.open(encoding='utf8') as f:rows=[json.loads(s) for s in f if s.strip()]
        matrix,_=bundle.features.transform([prior.input_text(r) for r in rows])
        if role=='internal':y=np.asarray([CLASSES.index(r['label']) for r in rows])
        else:
            with (ROOT/'experiments/http_diagnostic_v7_20261103/references.jsonl').open(encoding='utf8') as f:refs={r['id']:r for r in map(json.loads,f) if r}
            y=np.asarray([CLASSES.index(refs[r['id']]['label']) for r in rows])
        results[role]={'n':len(y),'heads':infer_save(bundle,matrix,rows,role,y)}
    write(RUN/'RESULTS.json',results)
    write(RUN/'EVALUATION_COMPLETE.json',{'created_unix':time(),'results_sha256':sha(RUN/'RESULTS.json'),'model_lock_sha256':sha(MODEL/'MODEL_LOCK.json'),'no_retuning':True})
    print('V11_EVALUATION_COMPLETE',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('snapshot','freeze','fit','evaluate'));args=p.parse_args()
    for d in (RUN,MODEL,AUDIT):
        if not d.is_dir() or d.is_symlink() or d.is_junction():raise ValueError('Physical version directories required')
    with threadpool_limits(limits=4):globals()[args.stage]()

if __name__=='__main__':main()
