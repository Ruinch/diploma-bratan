"""Streaming sparse feature cache; disk-backed CSR avoids multi-GB concatenation peaks."""
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from src.research_v14_20261104.modeling import load_checked as load_base
from src.request_features_v17_20261104 import Features
from .common import RUN, AUDIT, BASE, ROOT, sha, read, write, physical, initialize_paths, base_fit, records, prior


class Writer:
    def __init__(self, directory, columns):
        self.directory = physical(Path(directory), create=True)
        if (self.directory / 'MATRIX.json').exists():
            raise FileExistsError('Preserve completed feature cache')
        self.data = (self.directory / 'data.bin').open('xb')
        self.indices = (self.directory / 'indices.bin').open('xb')
        self.columns = columns; self.nnz = 0; self.ptr = [0]; self.rows = 0

    def add(self, matrix):
        x = matrix.tocsr(); x.sort_indices()
        if x.shape[1] != self.columns or self.nnz + x.nnz >= np.iinfo(np.int32).max:
            raise ValueError('CSR shape/32bit offset budget exceeded')
        np.asarray(x.data, dtype=np.float32).tofile(self.data)
        np.asarray(x.indices, dtype=np.int32).tofile(self.indices)
        self.ptr.extend((x.indptr[1:].astype(np.int64) + self.nnz).tolist())
        self.nnz += x.nnz; self.rows += x.shape[0]

    def close(self):
        self.data.close(); self.indices.close()
        with (self.directory / 'indptr.npy').open('xb') as f:
            np.save(f, np.asarray(self.ptr, dtype=np.int32), allow_pickle=False)
        obj = {'shape': [self.rows, self.columns], 'nnz': self.nnz,
               'files': {p: sha(self.directory / p) for p in ('data.bin', 'indices.bin', 'indptr.npy')},
               'source_feature_sha256': sha(ROOT / 'src/request_features_v17_20261104/features.py')}
        write(self.directory / 'MATRIX.json', obj)
        return obj


def load(directory, verify=False):
    directory = Path(directory)
    info = read(directory / 'MATRIX.json')
    index = read(directory.parent / 'INDEX.json')
    if info != index['matrices'][directory.name]:
        raise ValueError('Matrix metadata differs from role INDEX')
    if info['source_feature_sha256'] != sha(ROOT / 'src/request_features_v17_20261104/features.py'):
        raise ValueError('Feature implementation changed after preparation')
    if verify:
        for p, h in info['files'].items():
            if sha(directory / p) != h:
                raise ValueError('Feature cache checksum mismatch: ' + p)
    data = np.memmap(directory / 'data.bin', dtype=np.float32, mode='r', shape=(info['nnz'],))
    indices = np.memmap(directory / 'indices.bin', dtype=np.int32, mode='r', shape=(info['nnz'],))
    ptr = np.load(directory / 'indptr.npy', mmap_mode='r', allow_pickle=False)
    result = sparse.csr_matrix((data, indices, ptr), shape=tuple(info['shape']), copy=False)
    result.has_sorted_indices = True
    return result


def validate_role(name, rows, verify_files=True):
    folder = RUN / 'cache' / name
    index = read(folder / 'INDEX.json')
    _, y = prior.arrays(rows)
    if index['ids'] != [r['id'] for r in rows] or index['labels'] != y.tolist():
        raise ValueError('Cached request/target row alignment differs: ' + name)
    for kind in ('prefix', 'position'):
        x = load(folder / kind, verify=verify_files)
        if x.shape[0] != len(rows):
            raise ValueError('Cached row count differs')
    return index


def make_role(name, rows, features):
    out = physical(RUN / 'cache' / name, create=True)
    assert not (out / 'INDEX.json').exists(), 'Do not overwrite cache'
    a, b = Writer(out / 'prefix', 56798), Writer(out / 'position', features.dimension)
    started = perf_counter()
    for start in range(0, len(rows), 256):
        texts, _ = prior.arrays(rows[start:start + 256])
        x, _ = features.transform(texts)
        a.add(x[:, :56798]); b.add(x)
        if start % 4096 == 0:
            print('V17_PREPARE', name, start, '/', len(rows), 'seconds', round(perf_counter()-started, 1), flush=True)
    meta = {'prefix': a.close(), 'position': b.close(), 'wall_seconds': perf_counter()-started}
    ids = [r['id'] for r in rows]
    _, y = prior.arrays(rows)
    write(out / 'INDEX.json', {'ids': ids, 'labels': y.tolist(), 'matrices': meta})
    return {'INDEX_sha256': sha(out / 'INDEX.json'), 'rows': len(rows), 'matrices': meta}


def prepare_base():
    initialize_paths()
    assert not (RUN / 'PREPARED_BASE.json').exists()
    assert not (RUN / 'FIT_STARTED.json').exists()
    base = load_base(BASE); features = Features(base.features)
    rr, _ = base_fit()
    result = {'purpose': 'deterministic feature preparation only, no parameter learning or score selection',
              'feature_source_sha256': sha(ROOT / 'src/request_features_v17_20261104/features.py'), 'roles': {}}
    with threadpool_limits(limits=4):
        for role, rows in (('fit', rr), ('selection', records('selection')), ('calibration', records('calibration'))):
            result['roles'][role] = make_role(role, rows, features)
    write(RUN / 'PREPARED_BASE.json', result)
    print('V17_BASE_FEATURES_READY', flush=True)


if __name__ == '__main__':
    prepare_base()
