"""Stable local commands for experiments, candidate models and research releases."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.webattack import workspace as ws
from src.webattack import adapters


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('status', 'check'):
        sub.add_parser(command).add_argument('--json', action='store_true')
    predict = sub.add_parser('predict')
    predict.add_argument('input', nargs='?', type=Path)
    predict.add_argument('--representation', default='hidden_dropout_seed17')
    exp = sub.add_parser('experiment').add_subparsers(dest='action', required=True)
    new = exp.add_parser('create')
    new.add_argument('slug')
    new.add_argument('--date', required=True, help='Explicit YYYY-MM-DD; recorded date never inferred from old artifacts')
    new.add_argument('--title', required=True)
    for command in ('freeze', 'check'):
        exp.add_parser(command).add_argument('id')
    exp.add_parser('list')
    model = sub.add_parser('model').add_subparsers(dest='action', required=True)
    model.add_parser('register').add_argument('manifest')
    model.add_parser('list')
    rel = sub.add_parser('release').add_subparsers(dest='action', required=True)
    create = rel.add_parser('create')
    create.add_argument('id')
    create.add_argument('--model', required=True)
    create.add_argument('--validation', required=True)
    for command in ('check', 'activate'):
        rel.add_parser(command).add_argument('id')
    args = parser.parse_args(argv)
    try:
        if args.command in ('status', 'check', 'predict'):
            release, selected = ws.release_check(ROOT)
            adapter = adapters.get(ROOT, selected)
            if args.command == 'status':
                presence = adapter.status()
                result = {'project': 'Bayesian Web Attack Classification', 'method': selected['display_name'],
                          'model_id': selected['id'], 'research_release': release['id'],
                          'scope': release['scope'], 'automatic_blocking': False,
                          'listed_artifacts_present': presence['listed_artifacts_present'],
                          'new_closed_test': presence['new_closed_test'],
                          'full_scientific_integrity_checked': False}
            elif args.command == 'check':
                original = adapter.check()
                result = {'status': original['status'], 'selected_model': selected['display_name'],
                          'research_release': release['id'], 'unique_files_checked': original['unique_files_checked'],
                          'matched_unique_files': original['matched_unique_files'], 'failures': original['failures'],
                          'scope': 'Active manifest and validation bindings plus the unchanged scientific/thesis packages; no quality or label certification.'}
            else:
                request = str(args.input.expanduser().resolve()) if args.input else str(ROOT / 'data/examples/http/request_normal.json')
                adapters.validate_request(request)
                original = adapter.predict(request, args.representation)
                adapters.validate_prediction(original, selected['class_order'])
                result = {**original, 'schema': 'webattack.prediction/1', 'model_id': selected['id'],
                          'method': selected['display_name'], 'research_release': release['id'],
                          'automatic_blocking': False}
        elif args.command == 'experiment':
            if args.action == 'create':
                result = ws.experiment_create(ROOT, args.slug, args.date, args.title)
            elif args.action == 'freeze':
                result = ws.experiment_freeze(ROOT, args.id)
            elif args.action == 'check':
                result = ws.experiment_check(ROOT, args.id)
            else:
                result = ws.read(ws.safe(ROOT, 'experiments/catalog.json'))
        elif args.command == 'model':
            result = ws.model_register(ROOT, args.manifest) if args.action == 'register' else ws.read(ws.safe(ROOT, 'models/catalog.json'))
        elif args.action == 'create':
            result = ws.release_create(ROOT, args.id, args.model, args.validation)
        elif args.action == 'activate':
            result = ws.release_activate(ROOT, args.id)
        else:
            result, _ = ws.release_check(ROOT, args.id)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if args.command == 'status' and not result['listed_artifacts_present']:
            return 1
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print('Project error: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
