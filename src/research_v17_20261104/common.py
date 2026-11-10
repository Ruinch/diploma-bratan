"""Physical version paths and unchanged admitted base data."""
from pathlib import Path
from src.research_v16_20261104.data import base_fit, records as inherited_records, saved, prior, BASE, BASE_SHA
from src.data_v9_20261103.common import physical

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'experiments/repair_v17_20261104'
MODEL = ROOT / 'models/http_repair_v17_20261104'
AUDIT = ROOT / 'audits/repair_v17_20261104'
DATA = ROOT / 'data/releases/context_v17_20261104'
sha, read, write = prior.sha, prior.read, prior.write
CLASSES = ('normal', 'sqli', 'xss', 'command_injection', 'path_traversal')
ARMS = ('control', 'position', 'data', 'joint')
SEEDS = (17, 42, 73)
HEADS = ('strong', 'map_17', 'bayesian_17', 'map_42', 'bayesian_42', 'map_73', 'bayesian_73')


def read_jsonl(path):
    import json
    # Iterate LF records, never str.splitlines (which splits literal U+2028/2029).
    with Path(path).open('r', encoding='utf8', newline='') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def records(role):
    if role == 'external':
        folder = ROOT / 'experiments/http_diagnostic_v7_20261103'
        rr = read_jsonl(folder / 'inputs.jsonl')
        refs = {r['id']: r for r in read_jsonl(folder / 'references.jsonl')}
        return [dict(r, label=refs[r['id']]['label'], group_id=refs[r['id']]['group_id'], source=refs[r['id']]['cohort']) for r in rr]
    if role == 'normal_evaluation':
        from src.research_v14_20261104.data import new_rows
        return new_rows(role)
    return inherited_records(role)


def initialize_paths():
    for p in (RUN, MODEL, AUDIT, Path(__file__).parent):
        physical(p, create=True)


def head_parts(key):
    if key == 'strong':
        return 'strong', 17
    h, s = key.rsplit('_', 1)
    return h, int(s)
