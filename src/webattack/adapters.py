"""Reviewed model adapters. JSON may select an ID, never a Python import/command."""
import json
import math
from pathlib import Path
import subprocess
import sys


class ArchivedLaplaceAdapter:
    @staticmethod
    def supports(model):
        return model['id'] == 'last-layer-laplace-20261110'

    def __init__(self, root, model):
        self.root = Path(root)
        self.model = model

    def _run(self, command, *args):
        process = subprocess.run(
            [sys.executable, '-X', 'utf8', '-B', str(self.root / 'tools/v33.py'), command, *args],
            cwd=self.root, capture_output=True, text=True, encoding='utf-8')
        if process.returncode:
            raise ValueError(process.stderr or process.stdout)
        return json.loads(process.stdout)

    def status(self):
        value = self._run('status', '--json')
        return {k: value[k] for k in ('listed_artifacts_present', 'new_closed_test')}

    def check(self):
        value = self._run('check', '--json')
        return {k: value[k] for k in ('status', 'unique_files_checked', 'matched_unique_files', 'failures')}

    def predict(self, request, representation):
        value = self._run('predict', str(request), '--representation', representation)
        return {'representations': value['representations'], 'request_executed': value['request_executed'],
                'training_started': value['training_started_by_this_tool'],
                'review_decision': value['review_decision'], 'MI_is_error_probability': False,
                'uncertainty_scope': value['posterior_scope'], 'new_closed_test': value['new_closed_test']}


# Add a reviewed adapter class here for a genuinely different inference pipeline.
# It must implement supports(model), status(), check() and predict(request, representation).
# Keep unchanged method/decision values under the common prediction envelope.
ADAPTERS = {'archived-laplace': ArchivedLaplaceAdapter}


def supports(model):
    cls = ADAPTERS.get(model['adapter'])
    return cls is not None and cls.supports(model)


def get(root, model):
    if not supports(model):
        raise ValueError('No reviewed adapter for this model')
    return ADAPTERS[model['adapter']](root, model)


def validate_request(path):
    value = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict) or set(value) != {'method', 'url', 'body'} or any(not isinstance(v, str) for v in value.values()):
        raise ValueError('Input must contain exactly method, url and body strings')


def validate_prediction(value, class_order):
    if not isinstance(value, dict) or value.get('request_executed') is not False or value.get('training_started') is not False:
        raise ValueError('Offline prediction execution flags differ from the contract')
    representations = value.get('representations')
    if not isinstance(representations, dict) or not representations:
        raise ValueError('Prediction requires named representations and heads')
    for representation in representations.values():
        heads = representation.get('heads') if isinstance(representation, dict) else None
        if not isinstance(heads, dict) or not heads:
            raise ValueError('Prediction heads cannot be empty')
        for head in heads.values():
            if not isinstance(head, dict) or 'raw' not in head:
                raise ValueError('Every head requires raw class probabilities')
            for kind in ('raw', 'calibrated'):
                if kind not in head:
                    continue
                result = head[kind]
                probabilities = result.get('probabilities') if isinstance(result, dict) else None
                if not isinstance(probabilities, dict) or set(probabilities) != set(class_order) or result.get('class') not in class_order:
                    raise ValueError('Prediction class taxonomy differs from the contract')
                numbers = list(probabilities.values())
                if any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1 for x in numbers) or abs(sum(numbers) - 1) > 1e-6:
                    raise ValueError('Invalid predictive probability vector')
