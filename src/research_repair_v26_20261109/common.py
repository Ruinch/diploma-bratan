"""Version-local write-once paths and transitive immutable input bindings."""
from pathlib import Path
import json
import numpy as np
from src.research_mlp_v24_20261109.common import (
    sha, read, physical, now, opaque, weight_digest, environment,
)

ROOT = Path(__file__).resolve().parents[2]
NAME = 'repair_training_v26_20261109'
RUN = ROOT / 'experiments' / NAME
MODEL = ROOT / 'models' / NAME
SOURCE = Path(__file__).resolve().parent
V24_RUN = ROOT / 'experiments/mlp_dropout_v24_20261109'
V24_MODEL = ROOT / 'models/mlp_dropout_v24_20261109'
V17_RUN = ROOT / 'experiments/repair_v17_20261104'
CLASSES = ('normal', 'sqli', 'xss', 'command_injection', 'path_traversal')
SEEDS = (17, 42, 73)
ARMS = ('control', 'supplement')
RECIPES = {'plain': 0., 'dropout': .1}
HEADS = ('plain', 'dropout_det', 'dropout_mc64')


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def write(path, value):
    path = physical(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def save_npz(path, **values):
    path = physical(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        np.savez_compressed(handle, **values)


def absent(paths):
    for path in paths:
        physical(path)
        if path.exists():
            raise FileExistsError('Preserve write-once artifact: ' + str(path))


def check_protocol():
    lock = read(RUN / 'PROTOCOL_LOCK.json')
    if sha(RUN / 'PROTOCOL.json') != lock['sha256']:
        raise ValueError('V26 protocol changed')
    cfg = read(RUN / 'PROTOCOL.json')
    for field in ('source_files', 'small_inputs'):
        if not cfg.get(field):
            raise ValueError('Missing immutable bindings: ' + field)
        for name, digest in cfg[field].items():
            if sha(ROOT / name) != digest:
                raise ValueError('Locked file changed: ' + name)
    hp = cfg['training']
    expected = {'epochs': 4, 'batch_size': 512, 'supplement_batch_size': 64,
                'learning_rate': .001, 'weight_decay': 1e-5, 'hidden': 64,
                'supplement_fraction': .05}
    if any(hp[k] != v for k, v in expected.items()):
        raise ValueError('Unexpected V26 registered training configuration')
    if cfg['seeds'] != list(SEEDS) or cfg['class_order'] != list(CLASSES):
        raise ValueError('Unexpected seed or class order')
    # This is read-only and verifies every transitive source/data binding in V24.
    from src.research_mlp_v24_20261109.common import check_protocol as check_parent
    check_parent()
    return cfg


def job_folder(arm, seed, recipe):
    if arm not in ARMS or seed not in SEEDS or recipe not in RECIPES:
        raise ValueError('Unregistered training job')
    return physical(MODEL / arm / f'seed{seed}' / recipe)


def pair_folder(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError('Unregistered pair')
    return physical(MODEL / arm / f'seed{seed}')
