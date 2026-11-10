"""Append bounded, position-aware typed-record features to frozen V14 inputs.

Every byte of every accepted typed literal participates. Unlike first/last
windows or a global bag of ngrams, each ngram is bound to its record and to
its relative location at three resolutions. This is a finite sketch, not a
lossless sequence model or proof of request semantics. Hash collisions remain
possible. All parsing is inherited pure request parsing: no I/O or execution.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from src.research_v13_20261103.features import (
    extract_context, parse_feature_input, MAX_REQUEST_BYTES,
)

PREFIX_DIMENSION = 56798
EXTRA_DIMENSION = 16384
POSITION_BINS = (4, 16, 64)
NGRAM_WIDTHS = (1, 3, 7, 15)
MAX_LITERAL_BYTES = MAX_REQUEST_BYTES * 4
MAX_AGGREGATE_LITERAL_BYTES = MAX_REQUEST_BYTES * 8
MAX_RECORDS = 16384
TRANSFORM_BATCH_SIZE = 128
SEQUENCE_SCALE = np.float32(.20)
HASH_PERSON = b'HTTP-V17-order'

CONFIG = {
    'schema': 'request-features-v17-1',
    'prefix': 'exact frozen V14 Features.transform output, 56798 float32 columns',
    'extra_dimension': EXTRA_DIMENSION,
    'position_bins': list(POSITION_BINS),
    'ngram_widths_utf8_bytes': list(NGRAM_WIDTHS),
    'scale_l2_normalized_append': float(SEQUENCE_SCALE),
    'hash': 'BLAKE2b record identity + uint64 polynomial windows + SplitMix64; unsigned counts',
    'method': 'already in unchanged prefix; append binds each literal to typed field identity',
    'max_input_bytes_inherited': MAX_REQUEST_BYTES,
    'max_literal_bytes': MAX_LITERAL_BYTES,
    'max_aggregate_literal_bytes': MAX_AGGREGATE_LITERAL_BYTES,
    'max_records': MAX_RECORDS,
    'caps': 'reject with ValueError, never silently drop middle bytes or later fields',
    'decode_layers': 'raw, percent decode once, twice; identical layers coalesced using first index',
    'json_object_keys': 'canonical sorted by inherited typed parser; duplicate occurrence and array order preserved',
    'payload_input': 'explicit input_unit=payload, payload string; no fabricated HTTP wrapper',
    'features_excluded': ['source', 'label', 'response', 'status', 'ModSecurity messages', 'predictions'],
    'limitations': ['finite hashing collisions', 'relative bins are not arbitrary long-range syntax',
                    'no backend execution context', 'no new labels or learned vocabulary'],
}


def _record_seed(record, layer):
    identity = (record['channel'], record['keypath'], record['type'],
                record['occurrence'], layer)
    encoded = json.dumps(identity, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    return np.uint64(int.from_bytes(hashlib.blake2b(encoded, digest_size=8,
                                                person=HASH_PERSON).digest(), 'little'))


def _mix(values):
    """Elementwise SplitMix64 finalizer with specified wraparound semantics."""
    values = np.asarray(values, dtype=np.uint64)
    values = (values ^ (values >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    values = (values ^ (values >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return values ^ (values >> np.uint64(31))


def _powers(length):
    # Odd base has a multiplicative inverse modulo 2**64. Prefix sums allow
    # O(n) substring hashes for every width without n*width Python hashing.
    steps = np.arange(length, dtype=np.uint64)
    forward = np.power(np.uint64(257), steps, dtype=np.uint64)
    backward = np.power(np.uint64(pow(257, -1, 2**64)), steps, dtype=np.uint64)
    return forward, backward


def position_counts(context, *, return_audit=False):
    """Build one deterministic vector; include all accepted records/literals.

    No feature fitting, random seed, clock, filesystem or metadata is used.
    Limits are checked before allocating ngram work. The byte budget includes
    all distinct decode layers, nested JSON copies and key records.
    """
    records = context['records']
    if len(records) > MAX_RECORDS:
        raise ValueError('V17 order record budget exceeded')
    accepted = []
    total_bytes = 0
    layers_coalesced = 0
    max_length = 0
    for record in records:
        seen = set()
        for layer, literal in enumerate(record['layers']):
            # Retain case, unlike the old lowercased lexical context.
            literal_bytes = literal.encode('utf8')
            if literal_bytes in seen:
                layers_coalesced += 1
                continue
            seen.add(literal_bytes)
            length = len(literal_bytes)
            if length > MAX_LITERAL_BYTES:
                raise ValueError('V17 order literal byte budget exceeded')
            total_bytes += length
            if total_bytes > MAX_AGGREGATE_LITERAL_BYTES:
                raise ValueError('V17 order aggregate byte budget exceeded')
            accepted.append((record, layer, literal_bytes))
            max_length = max(max_length, length)
    counts = np.zeros(EXTRA_DIMENSION, dtype=np.float32)
    forward, backward = _powers(max_length)
    events = 0
    for record, layer, literal in accepted:
        record_seed = _record_seed(record, layer)
        length = len(literal)
        # Explicit record presence/empty strings, not a free-floating body bag.
        marker = np.asarray([record_seed ^ np.uint64(0xfedcba9876543210)], dtype=np.uint64)
        bucket = int((_mix(marker) & np.uint64(EXTRA_DIMENSION - 1))[0])
        counts[bucket] += 1
        events += 1
        if not length:
            continue
        values = np.frombuffer(literal, dtype=np.uint8).astype(np.uint64) + np.uint64(1)
        prefix = np.empty(length + 1, dtype=np.uint64)
        prefix[0] = 0
        np.cumsum(values * forward[:length], dtype=np.uint64, out=prefix[1:])
        for width in NGRAM_WIDTHS:
            if length < width:
                continue
            number = length - width + 1
            windows = (prefix[width:] - prefix[:-width]) * backward[:number]
            centers_twice = np.arange(number, dtype=np.uint64) * np.uint64(2) + np.uint64(width)
            for bins in POSITION_BINS:
                positions = centers_twice * np.uint64(bins) // np.uint64(2 * length)
                # Width/resolution/relative-position are combined as separate
                # identity factors before the avalanche, never a learned term.
                tag = np.uint64(width * 131071 + bins * 104729)
                tokens = windows ^ record_seed ^ tag ^ (positions * np.uint64(0x9e3779b97f4a7c15))
                buckets = (_mix(tokens) & np.uint64(EXTRA_DIMENSION - 1)).astype(np.intp)
                counts += np.bincount(buckets, minlength=EXTRA_DIMENSION).astype(np.float32)
                events += number
    audit = {
        'typed_records': len(records), 'distinct_literal_layers': len(accepted),
        'identical_decode_layers_coalesced': layers_coalesced,
        'literal_bytes_observed': total_bytes, 'literal_bytes_dropped': 0,
        'ngram_events': events, 'order_hash_nnz': int(np.count_nonzero(counts)),
        'cap_behavior': 'accepted_complete', 'middle_observed': True,
    }
    return (counts, audit) if return_audit else counts


class Features:
    """Pickle-safe wrapper; transform and fit_transform never fit the prefix."""
    prefix_dimension = PREFIX_DIMENSION
    sequence_dimension = EXTRA_DIMENSION

    def __init__(self, base):
        if base is None or getattr(base, 'dimension', None) != PREFIX_DIMENSION:
            raise ValueError('Already fitted V14 56798-column prefix is required')
        self.parent = base
        self.dimension = PREFIX_DIMENSION + EXTRA_DIMENSION
        self.sequence_slice = slice(PREFIX_DIMENSION, self.dimension)
        self.config = dict(CONFIG)
        self._names_cache = None

    def transform(self, texts):
        texts = list(texts)
        if not texts:
            result = sparse.csr_matrix((0, self.dimension), dtype=np.float32)
            return result, result
        blocks = []
        for start in range(0, len(texts), TRANSFORM_BATCH_SIZE):
            block = texts[start:start + TRANSFORM_BATCH_SIZE]
            # Validate/ignore non-request metadata exactly as the prefix does.
            contexts = [extract_context(parse_feature_input(text)) for text in block]
            appended = sparse.csr_matrix(np.stack([position_counts(c) for c in contexts]))
            appended = normalize(appended, norm='l2', copy=False) * SEQUENCE_SCALE
            prefix, _ = self.parent.transform(block)
            if prefix.shape != (len(block), self.prefix_dimension) or prefix.dtype != np.float32:
                raise ValueError('Frozen V14 prefix shape/dtype changed')
            joined = sparse.hstack((prefix, appended), format='csr', dtype=np.float32)
            joined.sort_indices()
            blocks.append(joined)
        result = sparse.vstack(blocks, format='csr', dtype=np.float32)
        return result, result

    def fit_transform(self, texts):
        return self.transform(texts)

    def diagnostics(self, texts):
        texts = list(texts)
        result = self.parent.diagnostics(texts)
        for item, text in zip(result, texts):
            _, audit = position_counts(extract_context(parse_feature_input(text)), return_audit=True)
            item.update({'v17_order': audit, 'prefix_dimension': self.prefix_dimension,
                         'total_dimension': self.dimension})
        return result

    def get_feature_names_out(self):
        if self._names_cache is None:
            prefix = list(self.parent.get_feature_names_out())
            if len(prefix) != self.prefix_dimension:
                raise ValueError('V14 feature names do not match prefix dimension')
            prefix.extend('typed_position_hash_bucket:' + str(i) for i in range(EXTRA_DIMENSION))
            self._names_cache = np.asarray(prefix, dtype=object)
            self._names_cache.flags.writeable = False
        return self._names_cache
