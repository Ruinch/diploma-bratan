"""Compare locked V28 heads on a local JSON request without sending it."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.predict_http_v27 import load_request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='UTF-8 JSON with exactly method, url, body')
    parser.add_argument('--arm', choices=('control', 'targeted'), required=True)
    parser.add_argument('--seed', type=int, choices=(17, 42, 73), default=17)
    args = parser.parse_args()
    try:
        row = load_request(args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    run = ROOT/'experiments/targeted_http_v28_20261109'
    required = [run/name for name in ('PROTOCOL_LOCK.json', 'TRAINING_COMPLETE.json',
                'MODEL_SELECTION.json', 'CALIBRATION_COMPLETE.json')]
    missing = [p.relative_to(ROOT).as_posix() for p in required if not p.is_file()]
    if missing:
        print(json.dumps({'version': 'V28', 'ready': False, 'missing': missing,
              'request_executed': False, 'training_started_by_this_tool': False}, indent=2))
        return 3
    try:
        from src.research_targeted_v28_20261109 import common, data, evaluation
        cfg, _, temperatures = evaluation.calibration_state()
        reuse = common.read(common.RUN/'REUSE.json')
        path = common.physical(ROOT/reuse['feature_reference_path'])
        if common.sha(path) != reuse['feature_reference_sha256']:
            raise ValueError('Changed frozen feature transform')
        import joblib
        import numpy as np
        from threadpoolctl import threadpool_limits
        from src.research_mlp_v24_20261109.metrics import temperature
        features = joblib.load(path)['features']
        with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
            output = features.transform([data.input_text(row)])
            x = output[0] if isinstance(output, tuple) else output
            raw = evaluation.predict_all(args.arm, args.seed, x, checked=cfg)
        def describe(p):
            k = int(np.argmax(p))
            return {'class': common.CLASSES[k], 'class_probability': float(p[k]),
                    'probabilities': dict(zip(common.CLASSES, map(float, p)))}
        heads = {}
        for head in common.HEADS:
            t = temperatures[(args.arm, args.seed)][head]
            heads[head] = {'raw': describe(raw[head+'_raw_p'][0]),
                           'calibrated': describe(temperature(raw[head+'_raw_p'], t)[0]),
                           'temperature': float(t)}
        print(json.dumps({'version': 'V28 targeted HTTP diagnostic', 'ready': True,
              'arm': args.arm, 'seed': args.seed,
              'selection_chosen_common_arm': common.read(run/'MODEL_SELECTION.json')['selection']['selected_arm'],
              'heads': heads, 'raw_MI_nats': float(raw['mi'][0]),
              'raw_MSP': float(raw['dropout_mc64_raw_p'][0].max()),
              'review_decision': None,
              'review_note': 'No validated operating MI threshold; MI is not an error probability.',
              'primary_model_changed': False, 'new_closed_test': False,
              'request_executed': False, 'training_started_by_this_tool': False},
              ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        print(json.dumps({'version': 'V28', 'ready': False,
              'status': 'integrity_or_readiness_error', 'reason': str(exc),
              'request_executed': False, 'training_started_by_this_tool': False}, indent=2))
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
