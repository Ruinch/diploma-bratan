"""V13 matched heads: same V12 maths, explicit context-feature dependency gate."""
import json
from pathlib import Path
from src.research_v9_20261103.modeling import load_checked as parent_load, CLASSES, diagonal_precision
from src.research_v11_20261103.modeling import Bundle as ParentBundle, Network
from .features import Features


class Bundle(ParentBundle):
    pass


def load_checked(folder):
    lock = json.loads((Path(folder)/'MODEL_LOCK.json').read_text(encoding='utf-8'))
    required = {'src/research_v13_20261103/features.py','src/research_v13_20261103/modeling.py',
                'src/research_v13_20261103/runner.py','src/research_v12_20261103/features.py'}
    if not required <= set(lock['source_files']):
        raise ValueError('Missing V13 context dependencies')
    if lock.get('protocol_path') != 'experiments/request_context_v13_20261103/PROTOCOL.json':
        raise ValueError('Unexpected V13 protocol')
    bundle = parent_load(folder)
    if not isinstance(bundle, Bundle) or not isinstance(bundle.features, Features):
        raise ValueError('Not a V13 bundle/features')
    if bundle.features.dimension != 56798:
        raise ValueError('Unexpected V13 dimension')
    if bundle.thresholds != lock['thresholds'] or bundle.temperatures != lock['temperatures']:
        raise ValueError('Serialized calibrated policy differs')
    return bundle
