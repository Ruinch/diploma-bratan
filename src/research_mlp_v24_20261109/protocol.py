"""Pre-fit, write-once protocol. All scientific choices are fixed before updates."""
from .common import *

def freeze():
    if list(MODEL.glob('seed*/TRAINING_STARTED.json')):raise RuntimeError('Training already started')
    for filename in ('PREFIT_MATH.json','PREFIT_TRAINER.json','DATA_REUSE_AUDIT.json'):
        if not (AUDIT/'review'/filename).exists():raise FileNotFoundError('Prefit review missing '+filename)
    reuse=read(RUN/'REUSE.json')
    source_files={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(SOURCE.glob('*.py'))}
    oldlock=read(PARENT_MODEL/'MODEL_LOCK.json');source_files.update(oldlock['source_files'])
    # Historical read-only data reader dependencies omitted from the old model lock.
    for name in ('src/research_v14_20261104/training.py','src/research_v15_20261104/training.py','src/research_v16_20261104/data.py'):
        source_files[name]=sha(ROOT/name)
    audit=read(AUDIT/'review/DATA_REUSE_AUDIT.json');small={}
    for item in audit['sources'].values():
        small[item['path']]=item['sha256_actual']
    for name in ('inputs.jsonl','references.jsonl'):
        p=ROOT/'experiments/http_diagnostic_v7_20261103'/name;small[p.relative_to(ROOT).as_posix()]=sha(p)
    for role in ('fit','selection','calibration','internal','external'):
        for name in ('INDEX.json','prefix/MATRIX.json'):
            p=PARENT/'cache'/role/name;small[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in (RUN/'REUSE.json',RUN/'fit_arrays.npz',MODEL/'feature_reference.joblib',PARENT/'PROTOCOL.json',PARENT_MODEL/'MODEL_LOCK.json',AUDIT/'review/PREFIT_MATH.json',AUDIT/'review/PREFIT_TRAINER.json',AUDIT/'review/DATA_REUSE_AUDIT.json'):
        small[p.relative_to(ROOT).as_posix()]=sha(p)
    cfg={'schema':'v24-paired-fresh-mlp-protocol-1','created_utc':now(),
       'purpose':'One separately trained plain MLP vs dropout-trained MLP; separate training and prediction effects.',
       'class_order':CLASSES,'seeds':SEEDS,'source_files':source_files,'small_inputs':small,
       'data':{'parent':'V17 control; no V17 R3 supplemental rows and no V19/V20/V21/V23 candidates',
          'roles':reuse['roles'],'inputs':'method, URL, body for HTTP; existing admitted weak payload rows retain input_unit=payload',
          'fit_units':reuse['fit_units'],'groups':'Reuse released row ordering and fixed group split; proxy grouping is heuristic, not application independence.',
          'feature_recipe':'Frozen fitted V13 features from V17 control, dimension56798 float32 CSR; no refit, SVD, response/source metadata or added features; same immutable prefix matrices.',
          'weights':reuse['weights'],'changed_optimization_contract':'Global expected V17 control weighted objective; deterministic full pass minibatches instead of old stochastic auxiliary sampling. No claim to reproduce V17 continuation.',
          'evaluation_status':'Both internal and external are old open development diagnostics; no new closed test. Prior results were known before this protocol.'},
       'training':{'initialization':'Fresh per-seed NumPy Generator: W1 N(0,.5^2), b1=0, W2 N(0,2/64), b2=0; identical arrays copied by reinitializing same seed in each recipe; no pretrained weights.',
          'hidden':64,'feature_dimension':56798,'outputs':5,'activation':'ReLU','dropout_arms':{'plain':0.,'dropout':.1},
          'epochs':18,'batch_size':512,'learning_rate':.001,'optimizer':'Adam','beta1':.9,'beta2':.999,'epsilon':1e-8,'weight_decay':1e-5,
          'weight_decay_scope':'L2 all four parameter arrays, included in loss and gradients; not decoupled AdamW',
          'loss':'mean(sample_weight * categorical CE) over batch length + .5 lambda sum(param^2); weights globally mean one, no per-batch re-normalization',
          'initialization_rng':'seed','order_rng':'seed+1000, new permutation each epoch, identical per paired recipe',
          'dropout_rng':'seed+2000, independent U per example/hidden unit; U consumed also for p=0; inverted dropout',
          'checkpoint':'All18epochs complete. Selection-only deterministic macro-F1 over all5 classes maximum, then NLL minimum, then earliest epoch. Separate checkpoint for each training recipe. MC and deterministic dropout heads share chosen weights.',
          'no_early_stopping':True,'blas_threads_per_worker':1,'parallel_workers':3,'rationale':'Fresh18-epoch historical V13/V14-scale budget predeclared; not tuned using development scores.'},
       'calibration':{'role':'original calibration23314, no added V14 role rows','method':'Independent scalar T for each of three heads and each seed; bounded logT optimize raw-probability-temperature NLL on [0.05,20], xatol1e-8, identity candidate included.',
          'MC_order':'Mean raw64 probabilities first, then one scalarT; MI computed from raw per-draw probabilities before calibration.',
          'lock_order':'All seed checkpoints fixed, then all scalar temperatures and model locks fixed, then development diagnostics.'},
       'inference':{'draws':64,'bank_seed':7151,'mask_bank':'default_rng(bank_seed+network.seed), one coherent mask per draw shared across rows; separate from training RNG',
          'chunk_size':512,'probability_dtype':'float64 after float32 network logits','MC_optimization':'Cache deterministic sparse input→hidden layer once; execute all64 hidden masks and output passes, include entropy/MI aggregation.',
          'heads':{'plain':'dropout0 fresh network deterministic','dropout_det':'dropout.1 fresh network, dropout off','dropout_mc64':'same dropout.1 selected weights,64 draws'}},
       'metrics':{'primary_classification':'macro-F1 over fixed5 labels, also supported-label macro-F1 (external lacks PT support); per-class precision/recall/F1; confusion true rows/pred columns',
          'undefined_class_metric':0,'binary_errors':'missed attack=true nonnormal predictednormal / all trueattacks; falsealarm=true normal predictednonnormal / all truenormal; report counts/denominators',
          'NLL':'Natural log true probability clipped to float64eps,1-eps; report clip count',
          'Brier':'mean over rows of SUM over5classes (p-onehot)^2, range0..2',
          'calibration':'ECE15 equal-width confidence bins [j/15,(j+1)/15), confidence1 inlast; weighted absolute accuracy-confidence difference; reliability bins; report raw and calibrated',
          'seed_summary':'Every seed plus arithmetic mean, sample std(ddof1), min/max, paired differences. Three training seeds on same diagnostics are not three independent datasets. No significance claim from small differences.'},
       'uncertainty':{'primary':'MI versus 1-MSP on identical RAW MC64 mean probabilities, identical predictions and rows; no ranking of MI against calibrated MSP in primary comparison',
          'reviewed_count':'floor(.20*N), exact same review budget for MI and MSP; lowest scores accepted; tie break lexicographic SHA256 opaque rowID',
          'target':'All incorrect class predictions among automatic decisions; report accepted-risk count/acceptedN and binary counts separately.',
          'AUROC':'Error is incorrect multiclass prediction; high score=review; null if only one event class.',
          'meaning':'MI nats measures disagreement in this dropout approximation, not probability of error or proof of a new attack mechanism; oracle review experiment does not establish human accuracy or deployment safety.'},
       'runtime':{'hardware':'Same host CPU, no GPU; threadpool_limits4; train workers must finish first',
          'inputs':'Sort original selection rows by SHA256 opaqueID, first256; identical rows/network inputs across heads/seeds',
          'batch_sizes':[1,32,256],'warmups':3,'head_repetitions':[50,25,15],'full_repetitions':[10,10,5],
          'components':['precomputed-feature head','feature extraction','full local feature+head'],
          'order':'Rotate head order across repetitions; all3seeds; save every raw duration, p50/p95, rows/second',
          'includes':'T scaling and outputaggregation; MC64 uses explicit hidden cache optimization; no network service/HTTP transport or human cost',
          'limitations':'Local CPU wall time with residual OS noise, no isolated server load experiment'},
       'LR':{'status':reuse['lr_status'],'matching':'Same feature map, fit rows, effective training weights and role splits independently checked. Historical hyperparameter/checkpoint rule differs. Do not represent it as new three-seed training.',
          'calibration':'Fit a new scalarT on the same calibration role using the declared rule; freeze before diagnostics.'},
       'restrictions':{'no_app_switch':True,'no_thesis_edits':True,'no_git':True,'no_installation':True,'no_new_data':True,'no_old_release_writes':True}}
    write(RUN/'ENVIRONMENT.json',environment())
    write(RUN/'PROTOCOL.json',cfg)
    write(RUN/'PROTOCOL_LOCK.json',{'created_utc':now(),'sha256':sha(RUN/'PROTOCOL.json'),'before_training':True})
    # Snapshot all scientific inputs, including large immutable matrix files once verified.
    preserve=dict(source_files);preserve.update(small)
    for role in reuse['roles']:
        for name,h in reuse['roles'][role]['matrix']['files'].items():preserve[(PARENT/'cache'/role/'prefix'/name).relative_to(ROOT).as_posix()]=h
    preserve[(PARENT_MODEL/'bundle.pkl').relative_to(ROOT).as_posix()]=sha(PARENT_MODEL/'bundle.pkl')
    for name in ('thesis/thesis_ru.tex','thesis/thesis_en.tex'):
        preserve[name]=sha(ROOT/name)
    # Physical V22 app only, never traverse the apps/detector junction.
    import os
    for directory,dirs,files in os.walk(ROOT/'apps/detector_context_v22_20261105',followlinks=False):
        dirs[:]=[d for d in dirs if d not in ('__pycache__','node_modules','.venv') and not (Path(directory)/d).is_junction() and not (Path(directory)/d).is_symlink()]
        for name in files:
            p=Path(directory)/name
            if not p.is_symlink():preserve[p.relative_to(ROOT).as_posix()]=sha(p)
    write(AUDIT/'PRESERVATION_BEFORE.json',{'created_utc':now(),'files':preserve,'note':'Hashes establish byte preservation, not label validity or detector quality.'})
    check_protocol();print('PROTOCOL_FROZEN',sha(RUN/'PROTOCOL.json'),flush=True)
