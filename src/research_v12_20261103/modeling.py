"""V12 reuses V11 heads; locks the new canonical extractor before unpickling."""
import json
from pathlib import Path
from src.research_v9_20261103.modeling import load_checked as parent_load,CLASSES,entropy,diagonal_precision
from src.research_v11_20261103.modeling import Bundle as V11Bundle,Network
from .features import Features

class Bundle(V11Bundle):pass

def load_checked(folder):
    lock=json.loads((Path(folder)/'MODEL_LOCK.json').read_text(encoding='utf8'))
    required={'src/research_v12_20261103/features.py','src/research_v12_20261103/modeling.py',
              'src/research_v11_20261103/features.py','src/research_v11_20261103/modeling.py',
              'src/research_v10_20261103/weights.py'}
    if not required<=set(lock['source_files']):raise ValueError('V12 dependency binding missing')
    if lock.get('protocol_path')!='experiments/v12_order_repair_20261103/PROTOCOL.json':raise ValueError('Unexpected V12 protocol')
    result=parent_load(folder)
    if not isinstance(result,Bundle) or not isinstance(result.features,Features):raise ValueError('Not V12 model/features')
    return result
