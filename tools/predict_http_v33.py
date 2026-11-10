"""Offline JSON comparison of locked shared-MAP last-layer Laplace heads."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.predict_http_v27 import load_request


def main():
    from src.research_laplace_v33_20261110.common import REPRESENTATIONS
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='UTF-8 JSON containing exactly method, url and body')
    p.add_argument('--representation',choices=('all',*REPRESENTATIONS),default='hidden_dropout_seed17')
    args=p.parse_args()
    try:row=load_request(args.input)
    except (OSError,UnicodeError,ValueError) as error:p.error(str(error))
    run=ROOT/'experiments/last_layer_laplace_v33_20261110'
    missing=[str((run/name).relative_to(ROOT)).replace('\\','/') for name in
        ('PROTOCOL_LOCK.json','TRAINING_COMPLETE.json','CALIBRATION_COMPLETE.json') if not (run/name).is_file()]
    if missing:
        print(json.dumps({'version':'V33','ready':False,'missing':missing,'request_executed':False,
            'training_started_by_this_tool':False},indent=2));return 3
    try:
        import joblib
        import numpy as np
        from threadpoolctl import threadpool_limits
        from src.research_laplace_v33_20261110 import common,data,evaluation
        from src.research_probe_v31_20261110.training import fixed_odds15
        from src.research_mlp_v24_20261109.metrics import temperature
        cfg,_,temperatures=evaluation.calibration_state();reuse=data.reuse_state();primary,_=data.banks()
        ref=common.physical(ROOT/reuse['feature_reference_path'])
        if common.sha(ref)!=reuse['feature_reference_sha256']:raise ValueError('Changed frozen HTTP transform')
        features=joblib.load(ref)['features'];results={}
        representations=REPRESENTATIONS if args.representation=='all' else (args.representation,)
        def describe(probability):
            k=int(np.argmax(probability))
            return {'class':common.CLASSES[k],'maximum_class_probability':float(probability[k]),
                'probabilities':dict(zip(common.CLASSES,map(float,probability)))}
        with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
            began=time.perf_counter();output=features.transform([data.input_text(row)])
            raw_x=output[0] if isinstance(output,tuple) else output
            feature_seconds=time.perf_counter()-began
            for representation in representations:
                began=time.perf_counter();x=data.transform_role(representation,raw_x)
                arrays,times=evaluation.predict_all(representation,x,primary_Z=primary,secondary_Z=None,store_draws=False)
                elapsed=time.perf_counter()-began;heads={}
                for head in common.HEADS:
                    raw=arrays[head+'_raw_p'];cal=temperature(raw,temperatures[representation][head]);scores=fixed_odds15(raw)[0]
                    item={'raw':describe(raw[0]),'calibrated':describe(cal[0]),
                        'temperature':float(temperatures[representation][head]),
                        'fixed_odds15_decision':{'class':common.CLASSES[int(scores.argmax())],
                            'normalized_classification_scores':dict(zip(common.CLASSES,map(float,scores))),
                            'scores_are_calibrated_probabilities':False},
                        'raw_MSP_uncertainty':float(1-raw[0].max())}
                    if head!='map':item.update(raw_MI_nats=float(arrays[head+'_mi'][0]),
                        raw_predictive_entropy_nats=float(arrays[head+'_predictive_entropy'][0]),
                        raw_expected_entropy_nats=float(arrays[head+'_expected_entropy'][0]))
                    heads[head]=item
                results[representation]={'heads':heads,'MAP_and_posterior_share_exact_refined_weights':True,
                    'primary_head':'mc64','single_request_seconds':elapsed,'prediction_timings':times}
        print(json.dumps({'version':'V33 last-layer Laplace diagnostic','ready':True,'representations':results,
            'initial_feature_extraction_seconds':feature_seconds,
            'timing_scope':'single offline request; excludes global lock validation and initial artifact loading; not server/p95',
            'posterior_scope':'generalized weighted pseudo posterior, last layer only; fixed encoder uncertainty omitted',
            'MI_is_error_probability':False,'review_decision':None,
            'review_note':'No validated operating review threshold; uncertainty does not confirm an attack mechanism.',
            'primary_model_changed':False,'new_closed_test':False,'request_executed':False,
            'training_started_by_this_tool':False},ensure_ascii=False,indent=2,allow_nan=False));return 0
    except (OSError,ValueError,KeyError,ArithmeticError) as error:
        print(json.dumps({'version':'V33','ready':False,'status':'integrity_or_readiness_error','reason':str(error),
            'request_executed':False,'training_started_by_this_tool':False},ensure_ascii=False,indent=2));return 4


if __name__=='__main__':raise SystemExit(main())
