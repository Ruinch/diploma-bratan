"""Explicit prepare/fit/evaluate stages for an exploratory payload experiment."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import sys
from time import perf_counter, time
import warnings
from urllib.parse import unquote

import numpy as np
import scipy
from scipy.optimize import minimize_scalar
from scipy.special import softmax
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, log_loss, roc_auc_score)
from threadpoolctl import threadpool_limits

from .modeling import Bundle, CLASSES, Features, Network, entropy, diagonal_precision

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "experiments/http_v8_20261103"
MODELS = ROOT / "models/http_v8_20261103"
DATA = ROOT / "data/releases/http_v8_20261103"
MODE = "http"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    encoded=json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with Path(path).open('x',encoding='utf8') as stream:
        stream.write(encoded)


def load_rows(role):
    # JSON permits literal Unicode U+0085/U+2028 inside string values. Only the
    # physical LF record delimiter may split JSONL; str.splitlines corrupts it.
    with (DATA / f"{role}.jsonl").open(encoding="utf8") as source:
        rows = [json.loads(s) for s in source if s.strip()]
    for row in rows:
        # Published release uses cmdi; model output retains project canonical spelling.
        if row.get("label") == "cmdi": row["label"] = "command_injection"
        if row.get("label") == "traversal": row["label"] = "path_traversal"
    if not rows or any(r["label"] not in CLASSES or not isinstance(input_text(r), str) for r in rows):
        raise ValueError("Invalid payload role")
    return rows


def input_text(row):
    if MODE == "payload":
        return row["payload"]
    # Exact request-only contract; provenance/label/headers/response never enter text.
    raw="METHOD=" + row["method"] + "\nURL=" + row["url"] + "\nBODY=" + row["body"]
    # Percent decoding is a derived view, not replacement of the original bytes.
    # '+' is preserved: a body is not assumed to be an HTML form.
    decoded_url=unquote(unquote(row['url'],encoding='utf8',errors='replace'),encoding='utf8',errors='replace')
    decoded_body=unquote(unquote(row['body'],encoding='utf8',errors='replace'),encoding='utf8',errors='replace')
    return raw+'\nDECODED_URL='+decoded_url+'\nDECODED_BODY='+decoded_body


def group_key(value):
    return value if isinstance(value,str) else json.dumps(value,sort_keys=True,separators=(",",":"))


def arrays(rows):
    return [input_text(r) for r in rows], np.array([CLASSES.index(r["label"]) for r in rows])


def nll(y, p):
    return float(log_loss(y, p, labels=list(range(len(CLASSES)))))


def temperature(p, y):
    lp = np.log(np.maximum(p, 1e-30))
    opt = minimize_scalar(lambda t: nll(y, softmax(lp / np.exp(t), axis=1)),
                          bounds=(np.log(.05), np.log(20)), method="bounded")
    return float(np.exp(opt.x))


def make_protocol():
    if (RUN / "PROTOCOL.json").exists():
        raise FileExistsError("Protocol already exists")
    release_lock = DATA / "RELEASE_LOCK.json"
    if not release_lock.exists(): release_lock=DATA/"RELEASE_MANIFEST.json"
    if not release_lock.exists(): raise FileNotFoundError("Release lock/manifest is required before protocol")
    protocol = {
      "schema": "training-v8-sparse-protocol-1", "created_unix": time(),
      "implementation_sha256": {str(p.relative_to(ROOT)):sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
      "status": "pre_fit", "unit": ("payload_string_not_http_request" if MODE == "payload" else "method_url_body_only_http_request"), "classes": CLASSES,
      "data": str(DATA.relative_to(ROOT)), "labels": "published_source_candidate_not_human_gold",
      "release_lock": str(release_lock.relative_to(ROOT)), "release_lock_sha256":sha(release_lock),
      "label_alias": {"cmdi":"command_injection","traversal":"path_traversal"},
      "human_exclusion_registry": "experiments/human45_v7_20261103/EXCLUSION_IDS_PRIVATE.json",
      "human_exclusion_registry_sha256":sha(ROOT/"experiments/human45_v7_20261103/EXCLUSION_IDS_PRIVATE.json"),
      "release_gate": "root FIT_ADMISSION.json requires exact protocol and all four role hashes; local research only",
      "exclusions": ["SSTI", "new 45 human review answers", "response fields", "ModSecurity messages"],
      "roles": ["fit", "selection", "calibration", "evaluation"],
      "features": {"fit_role_only": True, "analyzer": "char", "ngram_range": [2,5],
        "max_features": 40000, "min_df": 2, "lowercase": False, "sublinear_tf": True,
        "svd": None, "normalization": "train-only-vocabulary_IDF_then_L2_rows",
        "input_text": "raw METHOD/URL/BODY plus DECODED_URL/DECODED_BODY, twice percent-unquote UTF8 replacement, plus preserved"},
      "matched_models": {"strong": "multinomial_logistic_regression_on_same_original_sparse_TFIDF",
        "map": "dropout_trained_numpy_MLP_deterministic_dropout_off",
        "bayesian": "MC_dropout_same_MLP_weights_approximate_posterior",
        "pairing": "map and Bayesian have identical trained parameters; only inference differs"},
      "sparse_control": "alias_of_strong_exactly_same_input_matrix",
      "laplace_control": "fixed_LR_centre_diagonal_Laplace_fit_only_Hessian_independent_coordinates",
      "budget": {"seeds": [17,42,73], "dropout": [.1,.25], "hidden":64,
        "epochs":25, "early_stop_patience":4, "batch_size":512, "adam_lr":.001,
        "weight_decay":.00001, "class_weight": "none", "strong_C": [1.,10.],
        "sparse_C": [1.,10.], "max_threads":4},
      "selection": "maximize macroF1; NLL tie break; deterministic dropout-off for MLP; no seed selection",
      "calibration": "one scalar temperature per head/seed on predictive mean, NLL only, T in [.05,20]",
      "uncertainty": {"main_draws":64, "sensitivity_draws":128,
        "bank_seed":7151, "MI": "H(mean_raw_probability)-mean(H(raw_draw_probability)); nats",
        "MSP": "1-max(calibrated_predictive_mean)", "raw_MSP": "1-max(raw_predictive_mean)",
        "MI_not_calibrated_probability":True},
      "review": {"target_calibration_review_fraction": .2, "threshold_quantile":.8,
        "threshold_rule": "accept score<=quantile_higher; ties may reduce review; no evaluation tuning",
        "risk_coverage": [.5,.6,.7,.8,.9,1.], "ties": "fractional expectation within equal-score block",
        "paired_group_bootstrap":200},
      "metrics": ["accuracy", "macroF1", "per_class_PRF_support", "confusion",
        "NLL", "multiclass_Brier", "ECE15", "error_AUROC_AUPRC", "risk_coverage",
        "fixed_threshold_review", "accepted_attack_misses", "accepted_false_alarms"],
      "runtime": "CPU4threads; per-item warm feature+inference timing, 100 calibration inputs, excludes HTTP/audit/queue",
      "evaluation": "one open group-heldout role after model/hash lock and prediction seal; not independent application test",
      "limitations": ["source_candidate labels", "mixed published corpora; source_candidate labels", "some upstream application provenance unknown",
         "group heuristics do not certify all upstream lineage", "no production admission", "no guaranteed Bayesian advantage"],
      "sources": ["https://proceedings.mlr.press/v48/gal16.html", "https://proceedings.mlr.press/v70/guo17a.html",
        "https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html",
        ("https://www.kaggle.com/datasets/mreowie/web-application-attack-payload-dataset" if MODE=="payload" else
         "https://github.com/CyShield-Security-R-D/WAMM-Dataset-Repository")]
    }
    write(RUN / "PROTOCOL.json", protocol)
    print("PROTOCOL_LOCKED", sha(RUN / "PROTOCOL.json"), flush=True)


def train_network(x, y, xs, ys, dropout, seed, protocol):
    cfg = protocol["budget"]
    model = Network.initialize(x.shape[1], cfg["hidden"], dropout, seed)
    rng = np.random.default_rng(seed + 1000)
    first = [np.zeros_like(v) for v in model.weights]
    second = [np.zeros_like(v) for v in model.weights]
    step = 0
    best_key = (float("inf"), float("inf"))
    best_weights = None
    stale = 0
    records = []
    started = perf_counter()
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(len(y))
        epoch_losses = []
        for start in range(0, len(y), cfg["batch_size"]):
            idx = order[start:start+cfg["batch_size"]]
            mask = (rng.random((len(idx), cfg["hidden"])) >= dropout).astype(np.float32) / (1-dropout)
            loss, gradients = model.loss_gradient(x[idx], y[idx], mask, cfg["weight_decay"])
            if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in gradients):
                raise ArithmeticError("Nonfinite loss/gradient")
            step += 1
            for i, g in enumerate(gradients):
                first[i] *= .9
                first[i] += .1*g
                second[i] *= .999
                second[i] += .001*g*g
                model.weights[i] -= cfg["adam_lr"] * (first[i]/(1-.9**step)) / (np.sqrt(second[i]/(1-.999**step)) + 1e-8)
            epoch_losses.append(loss)
        probability = model.predict_proba(xs)
        macro = float(f1_score(ys, probability.argmax(axis=1), average="macro", labels=range(len(CLASSES)), zero_division=0))
        key = (-macro, nll(ys, probability))
        records.append({"epoch":epoch+1, "fit_batch_loss":float(np.mean(epoch_losses)),
                        "selection_macro_f1":macro,"selection_nll":key[1]})
        if key < best_key:
            best_key = key
            best_weights = [w.copy() for w in model.weights]
            best_epoch = epoch+1
            stale = 0
        else:
            stale += 1
        print(f"MLP seed={seed} p={dropout} epoch={epoch+1} F1={macro:.5f} NLL={key[1]:.5f}", flush=True)
        if stale >= cfg["early_stop_patience"]:
            break
    model.weights = best_weights
    return model, {"dropout":dropout,"seed":seed,"selected_epoch":best_epoch,
                   "selection_macro_f1":-best_key[0],"selection_nll":best_key[1],
                   "wall_seconds":perf_counter()-started,"epochs":records}


def fit():
    if (MODELS / "MODEL_LOCK.json").exists() or (RUN / "FIT_STARTED.json").exists():
        raise FileExistsError("Fit already started/locked; preserve it")
    protocol = json.loads((RUN / "PROTOCOL.json").read_text(encoding="utf8"))
    for name,digest in protocol['implementation_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('Implementation changed after protocol: '+name)
    admission_path=RUN/'FIT_ADMISSION.json'
    admission=json.loads(admission_path.read_text(encoding='utf8'))
    if admission.get('allowed') is not True or admission.get('protocol_sha256')!=sha(RUN/'PROTOCOL.json'):
        raise ValueError('Root admission must permit this exact protocol')
    if sha(ROOT/protocol["release_lock"])!=protocol["release_lock_sha256"]:
        raise ValueError("Release lock changed after protocol")
    amendment = RUN/"PRE_FIT_AMENDMENT.json"
    exclusion_contract = json.loads(amendment.read_text(encoding="utf8")) if amendment.exists() else protocol
    exclusion_file=ROOT/exclusion_contract["human_exclusion_registry"]
    if sha(exclusion_file)!=exclusion_contract["human_exclusion_registry_sha256"]:
        raise ValueError("Human exclusion registry changed")
    exclusions=json.loads(exclusion_file.read_text(encoding="utf8"))["records"]
    excluded_features={r["canonical_feature_object_sha256"] for r in exclusions}
    excluded_ids={r["record_id"] for r in exclusions}
    excluded_components={r["split_component_id"] for r in exclusions}
    role_hashes = {r:sha(DATA / f"{r}.jsonl") for r in protocol["roles"]}
    if admission.get('role_sha256') != role_hashes:
        raise ValueError('Role bytes differ from root admission')
    if protocol['features']['max_features']!=40000 or protocol['features']['svd'] is not None:
        raise ValueError('Protocol representation differs from implemented V8 recipe')
    # Hash evaluation bytes without parsing its labels. No evaluation arrays exist here.
    write(RUN / "FIT_STARTED.json", {"started_unix":time(),"protocol_sha256":sha(RUN / "PROTOCOL.json"),
                                    "role_sha256":role_hashes})
    started = perf_counter()
    fit_rows, selection_rows, calibration_rows = [load_rows(r) for r in protocol["roles"][:3]]
    for row in fit_rows+selection_rows+calibration_rows:
        if row.get("id",row.get("request_id")) in excluded_ids or group_key(row["group_id"]) in excluded_components:
            raise ValueError("Observed human diagnostic input/component in development role")
        if MODE=="http":
            canonical=json.dumps({k:row[k] for k in ["method","url","body"]},ensure_ascii=False,sort_keys=True,separators=(",",":"))
            if hashlib.sha256(canonical.encode("utf8")).hexdigest() in excluded_features:
                raise ValueError("Exact repeat of observed human case")
    for a,b in [(fit_rows,selection_rows),(fit_rows,calibration_rows),(selection_rows,calibration_rows)]:
        if {group_key(r["group_id"]) for r in a} & {group_key(r["group_id"]) for r in b}:
            raise ValueError("Cross-role group overlap")
    tx,y = arrays(fit_rows)
    ts,ys = arrays(selection_rows)
    tc,yc = arrays(calibration_rows)
    features = Features()
    print("FITTING_SPARSE_TFIDF",len(tx),flush=True)
    sparse, x = features.fit_transform(tx)
    spars, xs = features.transform(ts)
    sparc, xc = features.transform(tc)
    feature_seconds = perf_counter()-started
    selection = {"features_seconds":feature_seconds,"fit_rows":len(tx),"selection_rows":len(ts),
                 "calibration_rows":len(tc),"vocabulary":sparse.shape[1],
                 "representation": "original_sparse_TFIDF_no_SVD",
                 "strong_candidates":[],"sparse_candidates":[],"networks":{}}
    fitted = {}
    for kind, train_x, select_x, options in [("strong",x,xs,protocol["budget"]["strong_C"])]:
        for c in options:
            begin = perf_counter()
            m = LogisticRegression(C=c,max_iter=400,tol=1e-4,solver="lbfgs",random_state=17)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                m.fit(train_x,y)
            p = m.predict_proba(select_x)
            rec = {"C":c,"selection_macro_f1":float(f1_score(ys,p.argmax(axis=1),average="macro",labels=range(5),zero_division=0)),
                   "selection_nll":nll(ys,p),"wall_seconds":perf_counter()-begin,
                   "n_iter":m.n_iter_.tolist(),"warnings":[str(w.message) for w in caught]}
            selection[f"{kind}_candidates"].append(rec)
            print(kind,rec,flush=True)
            key = (-rec["selection_macro_f1"],rec["selection_nll"],c)
            if kind not in fitted or key < fitted[kind][0]:
                fitted[kind] = (key,m,c)
    fitted["sparse"] = fitted["strong"]
    selection["sparse_aliases_strong"] = True
    networks = {}
    for seed in protocol["budget"]["seeds"]:
        candidates = []
        for dropout in protocol["budget"]["dropout"]:
            model, history = train_network(x,y,xs,ys,dropout,seed,protocol)
            candidates.append(((-history["selection_macro_f1"],history["selection_nll"],dropout),model,history))
            write(RUN / f"selection_seed_{seed}_dropout_{dropout}.json",history)
        chosen = min(candidates,key=lambda a:a[0])
        networks[seed] = chosen[1]
        selection["networks"][str(seed)] = {"selected_dropout":chosen[1].dropout,
            "selected_epoch":chosen[2]["selected_epoch"],"selection_macro_f1":chosen[2]["selection_macro_f1"],
            "selection_nll":chosen[2]["selection_nll"]}
    bundle = Bundle(features,fitted["strong"][1],networks,fitted["sparse"][1],{}, {},
                    {"protocol_sha256":sha(RUN/"PROTOCOL.json"),"role_sha256":role_hashes,
                     "classes":CLASSES,"payload_only":MODE=="payload","source_candidate":True,
                     "input_unit":MODE})
    # Diagonal softmax Hessian; shared LR centre and representation, no refit.
    fit_probability=np.asarray(bundle.strong.predict_proba(sparse),dtype=np.float64)
    bundle.weight_precision,bundle.bias_precision=diagonal_precision(sparse,fit_probability,fitted['strong'][2])
    calibration = {}
    tasks = [("strong",17),("sparse",17),("laplace",17)] + [(h,s) for s in networks for h in ["map","bayesian"]]
    for head,seed in tasks:
        key = head if head in ("strong","sparse","laplace") else f"{head}_{seed}"
        result = bundle.predict_matrix(sparc,head=head,seed=seed)
        p = result["raw_probability"]
        t = temperature(p,yc)
        bundle.temperatures[key] = t
        calibrated = softmax(np.log(np.maximum(p,1e-30))/t,axis=1)
        score = 1-calibrated.max(axis=1)
        bundle.thresholds[key] = {"msp":float(np.quantile(score,.8,method="higher"))}
        if result["mutual_information"] is not None:
            bundle.thresholds[key]["mi"] = float(np.quantile(result["mutual_information"],.8,method="higher"))
        calibration[key] = {"temperature":t,"raw_nll":nll(yc,p),"calibrated_nll":nll(yc,calibrated),
                            "thresholds":bundle.thresholds[key]}
    bundle.metadata["selection"] = selection
    bundle.metadata["calibration"] = calibration
    with (MODELS / "bundle.pkl").open("xb") as f:
        pickle.dump(bundle,f,pickle.HIGHEST_PROTOCOL)
    write(RUN / "SELECTION.json",selection)
    write(RUN / "CALIBRATION.json",calibration)
    write(RUN / "FIT_SUMMARY.json", {"wall_seconds":perf_counter()-started,
       "protocol_sha256":sha(RUN/"PROTOCOL.json"),"selection":selection,
       "calibration":calibration,"evaluation_labels_read":False,
       "environment":{"python":sys.version,"numpy":np.__version__,"scipy":scipy.__version__,
                      "sklearn":sklearn.__version__,"platform":platform.platform(),"threads":4}})
    lock = {"schema":"http-v8-model-lock-1","locked_unix":time(),
      "protocol_sha256":sha(RUN/"PROTOCOL.json"),"role_sha256":role_hashes,
      "files": {"bundle.pkl":sha(MODELS/"bundle.pkl")},
      "source_files":{str(p.relative_to(ROOT)):sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
      "pre_fit_amendment_sha256":sha(amendment) if amendment.exists() else None,
      "fit_admission_sha256":sha(admission_path),
      "human_exclusion_registry_sha256":sha(exclusion_file),
      "fit_summary_sha256":sha(RUN/"FIT_SUMMARY.json"),
      "thresholds":bundle.thresholds,"temperatures":bundle.temperatures,
      "evaluation_labels_read":False,"scope":"v8_open_mixed_source_HTTP_development_not_production_admission"}
    write(MODELS / "MODEL_LOCK.json",lock)
    print("MODEL_LOCKED",sha(MODELS/"MODEL_LOCK.json"),flush=True)


def risk_at_coverage(errors,score,coverage):
    n = len(errors)
    amount = n*coverage
    order = np.argsort(score,kind="stable")
    sorted_score = score[order]
    cutoff = sorted_score[min(int(np.ceil(amount))-1,n-1)]
    low = score < cutoff
    tie = score == cutoff
    fraction = (amount-low.sum())/tie.sum()
    return float((errors[low].sum()+fraction*errors[tie].sum())/amount)


def basic_metrics(y,p):
    pred = p.argmax(axis=1)
    errors = pred != y
    conf = p.max(axis=1)
    ece = 0.
    bins = []
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        idx = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if idx.any():
            acc = float((~errors[idx]).mean())
            avg_conf = float(conf[idx].mean())
            ece += float(idx.mean())*abs(acc-avg_conf)
            bins.append({"lower":float(lo),"upper":float(hi),"n":int(idx.sum()),"accuracy":acc,"confidence":avg_conf})
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",labels=range(5),zero_division=0)),
        "nll":nll(y,p),"brier":float(np.mean(np.sum((p-np.eye(5)[y])**2,axis=1))),"ece15":ece,
        "calibration_bins":bins,"confusion":confusion_matrix(y,pred,labels=range(5)).tolist(),
        "per_class":classification_report(y,pred,labels=range(5),target_names=CLASSES,output_dict=True,zero_division=0),
        "attack_missed_as_normal":int(((y!=0)&(pred==0)).sum()),"normal_false_alarms":int(((y==0)&(pred!=0)).sum())}


def score_metrics(y,p,score,threshold):
    pred = p.argmax(axis=1)
    errors = (pred!=y).astype(float)
    accept = score <= threshold
    return {"error_auroc":float(roc_auc_score(errors,score)) if 0<errors.sum()<len(errors) else None,
      "error_auprc":float(average_precision_score(errors,score)) if errors.any() else None,
      "risk_coverage":{str(c):risk_at_coverage(errors,score,c) for c in [.5,.6,.7,.8,.9,1.]},
      "fixed_threshold":{"threshold":threshold,"review_count":int((~accept).sum()),"review_fraction":float((~accept).mean()),
        "accepted_count":int(accept.sum()),"accepted_errors":int(errors[accept].sum()),
        "accepted_error_rate":float(errors[accept].mean()) if accept.any() else None,
        "accepted_attack_missed_as_normal":int(((y!=0)&(pred==0)&accept).sum()),
        "accepted_normal_false_alarms":int(((y==0)&(pred!=0)&accept).sum()),
        "referred_errors":int(errors[~accept].sum())}}


def evaluate():
    if (RUN / "EVALUATION_STARTED.json").exists():
        raise FileExistsError("One-shot evaluation has already started")
    lock = json.loads((MODELS/"MODEL_LOCK.json").read_text(encoding="utf8"))
    if sha(MODELS/"bundle.pkl") != lock["files"]["bundle.pkl"] or sha(RUN/"PROTOCOL.json") != lock["protocol_sha256"]:
        raise ValueError("Model/protocol lock mismatch")
    for name,digest in lock["source_files"].items():
        if sha(ROOT/name)!=digest: raise ValueError("Source changed after lock")
    write(RUN/"EVALUATION_STARTED.json",{"started_unix":time(),"model_lock_sha256":sha(MODELS/"MODEL_LOCK.json")})
    with (MODELS/"bundle.pkl").open("rb") as f:
        bundle = pickle.load(f)
    # Stage A parses input records while intentionally not extracting labels.
    # The public file contains labels and is not a cryptographic blind separation.
    if sha(DATA/"evaluation.jsonl") != lock["role_sha256"]["evaluation"]:
        raise ValueError("Evaluation source changed")
    inputs = []
    ids = []
    with (DATA/"evaluation.jsonl").open(encoding="utf8") as f:
        for line in f:
            row=json.loads(line)
            inputs.append(input_text(row))
            ids.append(row.get('id',row.get("request_id",row.get("payload_id",str(len(ids))))))
    tasks=[("strong",17),("sparse",17),("laplace",17)]+[(h,s) for s in [17,42,73] for h in ["map","bayesian"]]
    predictions={}
    save={}
    evaluation_matrix,_=bundle.features.transform(inputs)
    for head,seed in tasks:
        key=head if head in ("strong","sparse","laplace") else f"{head}_{seed}"
        result=bundle.predict_matrix(evaluation_matrix,head=head,seed=seed)
        predictions[key]=result
        save[key+"_p"]=result["probability"]
        save[key+"_raw_p"]=result["raw_probability"]
        if result["mutual_information"] is not None:
            save[key+"_mi"]=result["mutual_information"]
            save[key+"_entropy"]=result["predictive_entropy"]
        print("PREDICTED",key,len(inputs),flush=True)
    # Sensitivity is prespecified and cannot choose a new deployed draw count.
    sensitivity=bundle.predict_matrix(evaluation_matrix,head="bayesian",seed=17,draws=128)
    save["bayesian_17_128_p"]=sensitivity["probability"]
    save["bayesian_17_128_mi"]=sensitivity["mutual_information"]
    np.savez_compressed(RUN/"PREDICTIONS_SEALED.npz",**save)
    write(RUN/"PREDICTION_SEAL.json",{"sealed_unix":time(),"prediction_sha256":sha(RUN/"PREDICTIONS_SEALED.npz"),
        "model_lock_sha256":sha(MODELS/"MODEL_LOCK.json"),"input_count":len(inputs),
        "labels_used_for_prediction":False,"source_public_labels_present_in_same_jsonl":True})
    write(RUN/'EVALUATION_INDEX.json',{'ids':ids,'class_order':CLASSES,
        'prediction_sha256':sha(RUN/'PREDICTIONS_SEALED.npz')})
    rows=load_rows("evaluation")
    _,y=arrays(rows)
    groups=np.array([group_key(r["group_id"]) for r in rows])
    group_ids,gi=np.unique(groups,return_inverse=True)
    metrics={"schema":"http-v8-evaluation-1","n":len(y),"groups":len(group_ids),"class_order":CLASSES,
             "class_counts":{c:int((y==i).sum()) for i,c in enumerate(CLASSES)},"heads":{},
             "role":"open_group_heldout_http_source_candidate_not_application_transfer"}
    for key,result in predictions.items():
        p=result["probability"]
        entry={"calibrated":basic_metrics(y,p),"raw":basic_metrics(y,result["raw_probability"]),
               "msp":score_metrics(y,p,1-p.max(axis=1),bundle.thresholds[key]["msp"])}
        if result["mutual_information"] is not None:
            mi=result["mutual_information"]
            entry["mi"]=score_metrics(y,p,mi,bundle.thresholds[key]["mi"])
            raw_msp=1-result["raw_probability"].max(axis=1)
            entry["raw_msp_risk80"]=risk_at_coverage((p.argmax(axis=1)!=y).astype(float),raw_msp,.8)
            # Paired group bootstrap on fixed, calibration-derived decisions.
            err=(p.argmax(axis=1)!=y).astype(float)
            am=(1-p.max(axis=1)) <= bundle.thresholds[key]["msp"]
            ai=mi<=bundle.thresholds[key]["mi"]
            counts=np.column_stack([np.bincount(gi,weights=am,minlength=len(group_ids)),
                 np.bincount(gi,weights=am*err,minlength=len(group_ids)),
                 np.bincount(gi,weights=ai,minlength=len(group_ids)),
                 np.bincount(gi,weights=ai*err,minlength=len(group_ids))])
            rng=np.random.default_rng(811)
            dif=[]
            for _ in range(200):
                sampled=rng.integers(0,len(group_ids),len(group_ids))
                a,b,c,d=counts[sampled].sum(axis=0)
                if a and c: dif.append(float(b/a-d/c))
            entry["paired_group_bootstrap_fixed_threshold_MSP_minus_MI_risk"]={
                "draws":len(dif),"groups":len(group_ids),"ci95":np.quantile(dif,[.025,.975]).tolist(),
                "positive_favors_MI":True,"workloads_not_forced_equal":True,
                "independence_limit":"heuristic template groups, upstream lineage unknown"}
        metrics["heads"][key]=entry
    # Paired macro-F1 intervals resample the same whole heuristic groups for both
    # heads. They describe this release, not independent applications.
    comparisons={}
    for a,b in [('strong','laplace')]+[(f'map_{s}',f'bayesian_{s}') for s in [17,42,73]]:
        pa=predictions[a]['probability'].argmax(axis=1)
        pb=predictions[b]['probability'].argmax(axis=1)
        def weighted_f1(pred,weights):
            cm=np.bincount(y*5+pred,weights=weights,minlength=25).reshape(5,5)
            den=cm.sum(axis=0)+cm.sum(axis=1)
            return float(np.divide(2*np.diag(cm),den,out=np.zeros(5),where=den>0).mean())
        rng=np.random.default_rng(919)
        delta=[]
        for _ in range(200):
            gw=np.bincount(rng.integers(0,len(group_ids),len(group_ids)),minlength=len(group_ids))
            rw=gw[gi]
            delta.append(weighted_f1(pb,rw)-weighted_f1(pa,rw))
        comparisons[b+'_minus_'+a]={'macro_f1_delta':weighted_f1(pb,np.ones(len(y)))-weighted_f1(pa,np.ones(len(y))),
            'paired_group_bootstrap_ci95':np.quantile(delta,[.025,.975]).tolist(),'draws':200,
            'positive_favors_bayesian':True,'independence_limit':'heuristic groups; not independent applications'}
    metrics['paired_comparisons']=comparisons
    base=predictions["bayesian_17"]
    from scipy.stats import spearmanr
    metrics["draw_sensitivity_seed17"]={"main_draws":64,"sensitivity_draws":128,
      "label_disagreement":int((base["probability"].argmax(axis=1)!=sensitivity["probability"].argmax(axis=1)).sum()),
      "mi_spearman":float(spearmanr(base["mutual_information"],sensitivity["mutual_information"]).statistic),
      "mean_absolute_probability_difference":float(np.mean(np.abs(base["probability"]-sensitivity["probability"]))),
      "sensitivity_macro_f1":basic_metrics(y,sensitivity["probability"])["macro_f1"]}
    np.savez_compressed(RUN/"EVALUATION_NUMERIC.npz",labels=y,group_index=gi,**save)
    write(RUN/"RESULTS.json",metrics)
    # Runtime uses calibration inputs; no predictions/thresholds are changed.
    runtime_rows=load_rows('calibration')
    timing={}
    for head in ["strong","map","bayesian","laplace"]:
        for row in runtime_rows[:5]:bundle.predict([input_text(row)],head=head,seed=17)
        ms=[]
        for row in runtime_rows[:100]:
            begin=perf_counter()
            bundle.predict([input_text(row)],head=head,seed=17)
            ms.append((perf_counter()-begin)*1000)
        timing[head]={"n":len(ms),"median_ms":float(np.median(ms)),"p95_ms":float(np.quantile(ms,.95))}
    write(RUN/"RUNTIME.json",{"scope":"warm per-item raw/dual-decode text+TFIDF+inference; excludes API validation, HTTP, storage, queue",
        "threads":4,"heads":timing})
    write(RUN/"EVALUATION_COMPLETE.json",{"completed_unix":time(),"results_sha256":sha(RUN/"RESULTS.json"),
        "numeric_sha256":sha(RUN/"EVALUATION_NUMERIC.npz"),"runtime_sha256":sha(RUN/"RUNTIME.json"),
        "training_or_threshold_adjustment_after_evaluation":False})
    print("EVALUATION_COMPLETE",flush=True)


def main():
    global DATA,RUN,MODELS,MODE
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["prepare","fit","evaluate"])
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--models",type=Path,default=MODELS)
    p.add_argument("--mode",choices=["payload","http"],default=MODE)
    args=p.parse_args()
    DATA=args.data.resolve()
    RUN=args.run.resolve()
    MODELS=args.models.resolve()
    MODE=args.mode
    for path in [DATA,RUN,MODELS]:
        if not path.is_dir() or path.is_symlink() or path.is_junction():
            raise ValueError("All data/run/model paths must be existing physical directories")
    with threadpool_limits(limits=4):
        {"prepare":make_protocol,"fit":fit,"evaluate":evaluate}[args.stage]()


if __name__=="__main__":main()
