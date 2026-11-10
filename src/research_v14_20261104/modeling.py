"""Same fitted V13 representation and matched point/posterior heads."""
import json
from pathlib import Path
from src.research_v9_20261103.modeling import load_checked as inherited_load
from src.research_v13_20261103.modeling import Bundle as V13Bundle, Network, CLASSES, diagonal_precision
from src.research_v13_20261103.features import Features


class Bundle(V13Bundle):
    pass


def load_checked(folder):
    lock = json.loads((Path(folder) / 'MODEL_LOCK.json').read_text(encoding='utf8'))
    required = {'src/research_v14_20261104/modeling.py', 'src/research_v14_20261104/runner.py',
                'src/research_v14_20261104/data.py', 'src/research_v14_20261104/training.py',
                'src/research_v13_20261103/features.py'}
    if not required <= set(lock['source_files']):
        raise ValueError('Missing V14 inherited/source dependencies')
    if lock.get('protocol_path') != 'experiments/json_context_v14_20261104/PROTOCOL.json':
        raise ValueError('Unexpected V14 protocol')
    result = inherited_load(folder)
    if not isinstance(result, Bundle) or not isinstance(result.features, Features):
        raise ValueError('Not a locally locked V14 bundle/V13 features')
    if result.features.dimension != 56798:
        raise ValueError('V13 feature dimension changed')
    if result.thresholds != lock['thresholds'] or result.temperatures != lock['temperatures']:
        raise ValueError('Serialized calibration policy differs from lock')
    return result
