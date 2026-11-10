"""Compare locked V27 heads on inert JSON method/url/body; no request is sent."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
ARMS = ('control', 'cost', 'boundary')
SEEDS = (17, 42, 73)
MAX_FIELD = 131072
MAX_FILE = 4*MAX_FIELD


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate top-level JSON field')
        result[key] = value
    return result


def validate_request(row):
    if not isinstance(row, dict) or set(row) != {'method', 'url', 'body'}:
        raise ValueError('Expected exactly method, url, body')
    if any(not isinstance(row[k], str) for k in row):
        raise ValueError('All request fields must be strings')
    if row['method'] not in ('GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'HEAD', 'OPTIONS'):
        raise ValueError('Unsupported HTTP method')
    if not row['url'] or any(len(row[k]) > MAX_FIELD for k in row):
        raise ValueError('Empty URL or oversized field')
    # Ensure valid Unicode scalars before hashing/vectorization; do not alter input.
    try:
        for value in row.values():
            value.encode('utf-8', errors='strict')
    except UnicodeEncodeError as exc:
        raise ValueError('Request contains an unpaired Unicode surrogate') from exc
    return row


def load_request(path):
    if path.stat().st_size > MAX_FILE:
        raise ValueError('Input JSON file exceeds 512 KiB')
    def reject_constant(value):
        raise ValueError('Non-finite JSON constant is not allowed')
    row = json.loads(path.read_text(encoding='utf-8-sig'),
                     object_pairs_hook=unique_object, parse_constant=reject_constant)
    return validate_request(row)


def missing_markers():
    run = ROOT / 'experiments/accuracy_v27_20261109'
    model = ROOT / 'models/accuracy_v27_20261109'
    required = [run / name for name in ('PROTOCOL.json', 'PROTOCOL_LOCK.json', 'REUSE.json',
                                       'TRAINING_COMPLETE.json', 'MODEL_SELECTION.json',
                                       'CALIBRATION_COMPLETE.json')]
    required.append(model / 'LR_CALIBRATION.json')
    for arm in ARMS:
        for seed in SEEDS:
            folder = model / arm / f'seed{seed}'
            required.extend(folder / name for name in ('MODEL_LOCK.json', 'CALIBRATION.json'))
    return [path.relative_to(ROOT).as_posix() for path in required if not path.is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='UTF-8 JSON containing exactly method, url, body')
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=17)
    args = parser.parse_args()
    try:
        row = load_request(args.input)
    except (OSError, UnicodeError, ValueError) as exc:
        parser.error(str(exc))
    missing = missing_markers()
    if missing:
        print(json.dumps({'version': 'V27', 'ready': False, 'status': 'not_ready',
                          'reason': 'All 18 fits and all model/calibration locks are required.',
                          'missing': missing, 'request_executed': False,
                          'training_started_by_this_tool': False}, ensure_ascii=False, indent=2))
        return 3
    # Only local frozen code is imported; calibration_state verifies the protocol,
    # selected weights, all fit receipts and all calibrations before any pickle load.
    try:
        from src.research_accuracy_v27_20261109 import common, data, evaluation
        cfg, _, temperatures = evaluation.calibration_state()
        reuse = common.read(common.RUN / 'REUSE.json')
        feature_path = common.physical(ROOT / reuse['feature_reference_path'])
        if common.sha(feature_path) != reuse['feature_reference_sha256']:
            raise ValueError('Frozen feature transform changed')
        import joblib
        import numpy as np
        from threadpoolctl import threadpool_limits
        from src.research_mlp_v24_20261109.metrics import temperature
        features = joblib.load(feature_path)['features']
        with threadpool_limits(limits=cfg['training']['blas_threads_per_worker']):
            transformed = features.transform([data.input_text(row)])
            x = transformed[0] if isinstance(transformed, tuple) else transformed
            raw = evaluation.predict_all(args.arm, args.seed, x, checked=cfg)
        heads = {}
        def describe(p):
            selected = int(np.argmax(p))
            return {'class': common.CLASSES[selected], 'class_probability': float(p[selected]),
                    'probabilities': dict(zip(common.CLASSES, map(float, p)))}
        for head in common.HEADS:
            uncalibrated = raw[head+'_raw_p'][0]
            t = temperatures[(args.arm, args.seed)][head]
            calibrated = temperature(raw[head+'_raw_p'], t)[0]
            heads[head] = {'raw': describe(uncalibrated), 'calibrated': describe(calibrated),
                           'temperature': float(t)}
        selected_arm = common.read(common.RUN / 'MODEL_SELECTION.json')['selection']['selected_arm']
        output = {'version': 'V27 diagnostic continuation', 'ready': True,
                  'arm': args.arm, 'seed': args.seed, 'selection_chosen_common_arm': selected_arm,
                  'primary_model_changed': False, 'heads': heads,
                  'raw_MI_nats': float(raw['mi'][0]),
                  'raw_MSP': float(raw['dropout_mc64_raw_p'][0].max()),
                  'review_decision': None,
                  'review_note': 'No validated operating MI threshold. MI is not an error probability.',
                  'new_closed_test': False, 'request_executed': False,
                  'training_started_by_this_tool': False}
        print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, ArithmeticError) as exc:
        print(json.dumps({'version': 'V27', 'ready': False, 'status': 'integrity_or_readiness_error',
                          'reason': str(exc), 'request_executed': False,
                          'training_started_by_this_tool': False}, ensure_ascii=False, indent=2))
        return 4


if __name__ == '__main__':
    raise SystemExit(main())
