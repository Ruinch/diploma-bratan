"""Read-only reuse of frozen V14 data and saved probability arrays."""
from pathlib import Path
import json
import numpy as np
from src.research_v9_20261103 import runner as prior
from src.research_v14_20261104.data import new_rows
from src.research_v14_20261104.training import weights_for
from src.data_v9_20261103.common import physical

ROOT = prior.ROOT
RUN = ROOT / 'experiments/recall_v16_20261104'
MODEL = ROOT / 'models/recall_guard_v16_20261104'
AUDIT = ROOT / 'audits/recall_v16_20261104'
BASE = ROOT / 'models/http_v14_20261104'
BASE_RUN = ROOT / 'experiments/json_context_v14_20261104'
BASE_SHA = 'bdcca697e5e46d0110f87a590f83ed0638138dad790a1b9a584f01b79b25ef27'
sha, read, write = prior.sha, prior.read, prior.write
HEADS = ('strong', 'map_17', 'bayesian_17', 'map_42', 'bayesian_42', 'map_73', 'bayesian_73', 'laplace', 'ensemble')


def base_fit():
    old = prior.load_rows('fit')
    extra = new_rows('fit')
    weights, _ = weights_for(old, len(prior.load_rows('fit', False)), extra)
    return old + extra, weights


def records(role):
    if role == 'normal_evaluation':
        return new_rows(role)
    if role == 'external':
        directory = ROOT / 'experiments/http_diagnostic_v7_20261103'
        values = read_jsonl(directory / 'inputs.jsonl')
        refs = {r['id']: r for r in read_jsonl(directory / 'references.jsonl')}
        return [dict(r, label=refs[r['id']]['label'], group_id=refs[r['id']]['group_id'], source=refs[r['id']]['cohort']) for r in values]
    return prior.load_rows('evaluation' if role == 'internal' else role)


def read_jsonl(p):
    return [json.loads(line) for line in Path(p).read_text(encoding='utf8').splitlines() if line.strip()]


def saved(role, rr=None):
    rr = records(role) if rr is None else rr
    with np.load(BASE_RUN / (role + '_NUMERIC.npz'), allow_pickle=False) as z:
        ids = z['ids'].astype(str).tolist()
        lookup = {v: i for i, v in enumerate(ids)}
        wanted = [r['id'] for r in rr]
        ix = [lookup[v] for v in wanted]
        assert len(wanted) == len(set(wanted)) and all(v in lookup for v in wanted)
        out = {k: z[k][ix] for k in z.files if z[k].ndim and len(z[k]) == len(ids)}
    _, y = prior.arrays(rr)
    assert np.array_equal(out['labels'], y)
    return out
