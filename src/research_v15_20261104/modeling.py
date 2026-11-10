"""V15 stores separate matched arms, sharing the frozen V13 feature class."""
import json
from pathlib import Path
from src.research_v9_20261103.modeling import load_checked as inherited_load
from src.research_v14_20261104.modeling import Bundle as ParentBundle
from src.research_v13_20261103.features import Features
from src.research_v11_20261103.modeling import Network
from src.research_v9_20261103.modeling import CLASSES, diagonal_precision


class Bundle(ParentBundle):
    pass


def load_checked(folder):
    folder = Path(folder)
    lock = json.loads((folder / 'MODEL_LOCK.json').read_text(encoding='utf8'))
    required = {'src/research_v15_20261104/modeling.py', 'src/research_v15_20261104/training.py',
                'src/research_v15_20261104/runner.py', 'src/research_v15_20261104/data.py',
                'src/research_v13_20261103/features.py'}
    if not required <= set(lock['source_files']):
        raise ValueError('Missing V15 source dependencies')
    if lock.get('protocol_path') != 'experiments/synthetic_v15_20261104/PROTOCOL.json':
        raise ValueError('Unexpected V15 protocol')
    result = inherited_load(folder)
    if not isinstance(result, Bundle) or not isinstance(result.features, Features):
        raise ValueError('Unexpected local V15 bundle/features')
    if result.features.dimension != 56798 or result.metadata.get('arm') not in ('control', 'augmented'):
        raise ValueError('Wrong V15 dimension/arm')
    if result.metadata['arm'] != lock.get('arm') or folder.name != lock['arm']:
        raise ValueError('Arm differs between folder, lock and bundle')
    if result.temperatures != lock['temperatures'] or result.thresholds != lock['thresholds']:
        raise ValueError('Policy differs from serialized V15 lock')
    return result
