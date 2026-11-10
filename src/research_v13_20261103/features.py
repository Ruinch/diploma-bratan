"""Bounded, request-only context appended to an unchanged fitted V12 prefix.

The 16,384 new columns reserve 64 explicit numeric columns and 16,320
deterministically hashed context columns. These are syntactic observations,
never attack rules or application semantics. URLs and body contents are data.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from urllib.parse import unquote, unquote_plus, urlsplit

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

from src.research_v9_20261103.features import METHODS
from src.research_v11_20261103.features import STRUCTURAL_NAMES

EXTRA_DIMENSION = 16384
NUMERIC_DIMENSION = 64
CONTEXT_DIMENSION = EXTRA_DIMENSION - NUMERIC_DIMENSION
CONTEXT_SCALE = np.float32(.20)
NUMERIC_SCALE = np.float32(.10)
MAX_REQUEST_BYTES = 262144
MAX_FIELDS = 16384
MAX_DEPTH = 32
MAX_NESTED_JSON = 2
MAX_LEXICAL_CHARACTERS = 1024
MAX_TOKENS = 65536
TRANSFORM_BATCH_SIZE = 256
MAX_TOKEN_KEYPATH_CHARACTERS = 160
PUNCTUATION = tuple("%'\"<>();|&${}/\\\r\n+=:[]")
KEYWORDS = ('select', 'union', 'sleep', 'waitfor', 'doctype', 'entity',
            'system', 'cat', 'whoami', '$ne', 'constructor')
_VALID_PERCENT = re.compile(r'%[0-9a-fA-F]{2}')
_DOUBLE_PERCENT = re.compile(r'%25[0-9a-fA-F]{2}', re.IGNORECASE)
_MALFORMED_PERCENT = re.compile(r'%(?![0-9a-fA-F]{2})')
_KEYWORD = re.compile(r'(?<![\w$])(?:' + '|'.join(re.escape(x) for x in KEYWORDS) + r')(?![\w$])', re.IGNORECASE)

NUMERIC_NAMES = (
    tuple('punctuation_present:' + repr(c) for c in PUNCTUATION)
    + tuple('punctuation_log_count:' + repr(c) for c in PUNCTUATION)
    + ('url_log_characters', 'url_log_bytes', 'body_log_characters', 'body_log_bytes',
       'url_log_percent_escape', 'url_log_double_escape', 'url_log_malformed_percent',
       'body_log_percent_escape', 'body_log_double_escape', 'body_log_malformed_percent',
       'url_log_longest_repeat', 'body_log_longest_repeat', 'log_records',
       'json_log_depth', 'log_nested_json', 'log_duplicate_keys', 'log_query_pairs',
       'log_form_pairs', 'log_parse_errors', 'log_lexical_truncations'))
assert len(PUNCTUATION) == 22 and len(NUMERIC_NAMES) == NUMERIC_DIMENSION


class JSONObject(list):
    """Ordered pairs retain duplicate keys; arrays remain ordinary lists."""


def _identity(tokens):
    return tokens


def _strict_json(text):
    def bad_constant(value):
        raise ValueError('Non-finite JSON constant: ' + value)
    return json.loads(text, object_pairs_hook=JSONObject, parse_constant=bad_constant)


def _pointer(key):
    return str(key).replace('~', '~0').replace('/', '~1')


def _validate_row(row):
    if not isinstance(row, dict):
        raise ValueError('A typed request object is required')
    if row.get('input_unit') == 'payload':
        if not isinstance(row.get('payload'), str):
            raise ValueError('Payload must be a string')
        clean = {'input_unit': 'payload', 'payload': row['payload']}
    else:
        if any(not isinstance(row.get(k), str) for k in ('method', 'url', 'body')):
            raise ValueError('HTTP method/url/body must be strings')
        clean = {k: row[k] for k in ('method', 'url', 'body')}
    if sum(len(v.encode('utf8')) for v in clean.values()) > MAX_REQUEST_BYTES:
        raise ValueError('Request feature byte budget exceeded')
    return clean


def parse_feature_input(text):
    """Admission metadata is deliberately ignored, never vectorized."""
    if not isinstance(text, str):
        raise TypeError('Feature input must be an explicit JSON string')
    try:
        return _validate_row(json.loads(text))
    except (ValueError, RecursionError) as exc:
        raise ValueError('Invalid feature input: ' + str(exc)) from exc


def _longest_repeat(text):
    best = run = 0
    previous = None
    for c in text:
        run = run + 1 if c == previous else 1
        best = max(best, run)
        previous = c
    return best


def extract_context(row):
    """Return bounded typed records and counts; no inference, execution or I/O.

    Object-key order is canonicalized, but duplicate-key and array order remain
    observable. Layer zero is literal field text; subsequent percent decodes
    are separate tagged observations, never asserted backend equivalences.
    """
    row = _validate_row(row)
    records = []
    stats = Counter()
    errors = []
    nodes = 0

    def add(channel, path, kind, literal='', occurrence=0, form_decode=False):
        if len(records) >= MAX_FIELDS:
            raise ValueError('Context field budget exceeded')
        layers = [literal]
        for layer in range(2):
            # Form plus decoding occurs once, then subsequent layers use unquote.
            decoder = unquote_plus if form_decode and layer == 0 else unquote
            try:
                decoder(layers[-1], encoding='utf8', errors='strict')
            except UnicodeDecodeError:
                errors.append('percent_utf8_invalid')
            layers.append(decoder(layers[-1], encoding='utf8', errors='replace'))
        records.append({'channel': channel, 'keypath': path, 'type': kind,
                        'occurrence': occurrence, 'layers': tuple(layers)})

    def walk(obj, path='', depth=0, nested=0):
        nonlocal nodes
        nodes += 1
        if nodes > MAX_FIELDS or depth > MAX_DEPTH:
            raise ValueError('JSON context node/depth budget exceeded')
        stats['json_depth'] = max(stats['json_depth'], depth)
        if isinstance(obj, JSONObject):
            add('body_json', path, 'object', str(len(obj)))
            occurrences = Counter()
            # Stable sort retains order of repeated identical keys.
            for key, value in sorted(obj, key=lambda pair: pair[0]):
                occurrences[key] += 1
                if occurrences[key] > 1:
                    stats['duplicate_keys'] += 1
                child = path + '/k:' + _pointer(key)
                add('body_json_key', child, 'key', key, occurrences[key] - 1)
                walk(value, child + '/o:' + str(occurrences[key] - 1), depth + 1, nested)
        elif isinstance(obj, list):
            add('body_json', path, 'array', str(len(obj)))
            for index, value in enumerate(obj):
                walk(value, path + '/i:' + str(index), depth + 1, nested)
        elif isinstance(obj, str):
            add('body_json', path, 'string', obj)
            if nested < MAX_NESTED_JSON and obj.lstrip().startswith(('{', '[')):
                try:
                    parsed = _strict_json(obj)
                except (ValueError, RecursionError):
                    errors.append('nested_json_invalid')
                else:
                    stats['nested_json'] += 1
                    walk(parsed, path + '/nested:' + str(nested + 1), depth + 1, nested + 1)
        elif obj is None:
            add('body_json', path, 'null', 'null')
        elif isinstance(obj, bool):
            add('body_json', path, 'boolean', 'true' if obj else 'false')
        elif isinstance(obj, (int, float)):
            add('body_json', path, 'number', json.dumps(obj, allow_nan=False))
        else:
            raise ValueError('Unsupported JSON scalar')

    def pairs(raw, channel):
        if not raw:
            return
        parts = raw.split('&')
        if len(parts) > MAX_FIELDS:
            raise ValueError('Query/form field budget exceeded')
        seen = Counter()
        ordered = []
        for part in parts:
            key, separator, value = part.partition('=')
            decoded_key = unquote_plus(key, encoding='utf8', errors='replace')
            ordered.append((decoded_key, key, value, bool(separator)))
        # Unique keys are independent; repeated-key relative order is retained.
        for decoded_key, key, value, has_equal in sorted(ordered, key=lambda pair: pair[0]):
            occurrence = seen[decoded_key]
            seen[decoded_key] += 1
            path = '/k:' + _pointer(decoded_key)
            add(channel + '_key', path, 'key', key, occurrence, form_decode=True)
            add(channel, path, 'string_equal' if has_equal else 'string_bare', value,
                occurrence, form_decode=True)
            stats['query_pairs' if channel == 'query' else 'form_pairs'] += 1

    if row.get('input_unit') == 'payload':
        add('payload', '', 'string', row['payload'])
        raw_url, body = '', row['payload']
    else:
        raw_url, body = row['url'], row['body']
        parsed = urlsplit(raw_url)
        add('path', '', 'string', parsed.path)
        pairs(parsed.query, 'query')
        if body:
            try:
                parsed_body = _strict_json(body)
            except (ValueError, RecursionError):
                if body.lstrip().startswith(('{', '[')):
                    errors.append('body_json_invalid')
                parts = body.split('&')
                is_form = bool(re.match(r'^[^&=\s]+=.*', body, re.DOTALL)) and all('=' in p and p.partition('=')[0] for p in parts)
                if is_form:
                    pairs(body, 'body_form')
                else:
                    add('body_opaque', '', 'string', body)
            else:
                walk(parsed_body)
        else:
            add('body_empty', '', 'empty')
    stats['records'] = len(records)
    stats['parse_errors'] = len(errors)
    stats['channels'] = tuple(sorted({r['channel'] for r in records}))
    stats['json_key_records'] = sum(r['channel'] == 'body_json_key' for r in records)
    stats['json_type_records'] = sum(r['channel'] == 'body_json' for r in records)
    return {'records': records, 'stats': dict(stats), 'errors': tuple(errors),
            'raw_url': raw_url, 'raw_body': body}


def semantic_records(context):
    """Canonical typed view, excluding raw/percent spelling and parser errors."""
    result = []
    for record in context['records']:
        layer = record['layers'][1] if record['channel'].startswith(('query', 'body_form')) else record['layers'][0]
        result.append((record['channel'], record['keypath'], record['type'],
                       record['occurrence'], layer))
    return tuple(result)


def context_tokens(context):
    """Independent field n-grams: no invented adjacency between two values."""
    tokens = []
    truncated = 0
    for record in context['records']:
        # JSON object serialization is deliberately excluded: key order and
        # whitespace are represented by the canonical typed records instead.
        path = record['keypath']
        if len(path) > MAX_TOKEN_KEYPATH_CHARACTERS:
            path = path[:80] + '/keypath_sha256:' + hashlib.sha256(path.encode('utf8')).hexdigest()[:32]
        prefix = json.dumps((record['channel'], path, record['type'],
                             record['occurrence']), ensure_ascii=False, separators=(',', ':'))
        tokens.append('field:' + prefix)
        for layer_number, literal in enumerate(record['layers']):
            tag = prefix + '|decode:' + str(layer_number) + '|'
            literal = literal.lower()
            if len(literal) > MAX_LEXICAL_CHARACTERS:
                half = MAX_LEXICAL_CHARACTERS // 2
                literal = literal[:half] + literal[-half:]
                truncated += 1
            tokens.append(tag + 'empty' if not literal else tag + 'length:' + str(min(len(literal), MAX_LEXICAL_CHARACTERS)))
            # Unigrams ensure short/unseen values remain observable.
            tokens.extend(tag + 'char:' + c for c in sorted(set(literal)))
            for width in (2, 3, 4, 5):
                tokens.extend(tag + 'ngram:' + literal[start:start + width]
                              for start in range(max(0, len(literal) - width + 1)))
            tokens.extend(tag + 'keyword:' + m.group(0).lower() for m in _KEYWORD.finditer(literal))
            if len(tokens) > MAX_TOKENS:
                tokens = tokens[:MAX_TOKENS]
                tokens.append('context_token_budget_truncated')
                truncated += 1
                break
        if len(tokens) >= MAX_TOKENS:
            break
    tokens.extend('parse_error:' + error for error in sorted(set(context['errors'])))
    if context['stats'].get('duplicate_keys', 0):
        tokens.append('duplicate_json_keys_present')
    context['stats']['lexical_truncations'] = truncated
    return tokens


def numeric_values(context):
    url, body = context['raw_url'], context['raw_body']
    raw = url + body
    stats = context['stats']
    counts = [raw.count(c) for c in PUNCTUATION]
    tail = [len(url), len(url.encode('utf8')), len(body), len(body.encode('utf8')),
            len(_VALID_PERCENT.findall(url)), len(_DOUBLE_PERCENT.findall(url)), len(_MALFORMED_PERCENT.findall(url)),
            len(_VALID_PERCENT.findall(body)), len(_DOUBLE_PERCENT.findall(body)), len(_MALFORMED_PERCENT.findall(body)),
            _longest_repeat(url), _longest_repeat(body), stats.get('records', 0),
            stats.get('json_depth', 0), stats.get('nested_json', 0), stats.get('duplicate_keys', 0),
            stats.get('query_pairs', 0), stats.get('form_pairs', 0), stats.get('parse_errors', 0),
            stats.get('lexical_truncations', 0)]
    return np.asarray([float(c > 0) for c in counts] + np.log1p(np.minimum(counts + tail, MAX_REQUEST_BYTES)).tolist(), dtype=np.float32)


class Features:
    """Frozen parent wrapper: fit_transform never fits the V12 vocabulary."""
    short_dimension = 384
    structural_dimension = len(STRUCTURAL_NAMES)
    context_dimension = CONTEXT_DIMENSION
    numeric_dimension = NUMERIC_DIMENSION

    def __init__(self, base=None):
        if base is None or not hasattr(base, 'structural_slice'):
            raise ValueError('An already fitted V12 Features object is required')
        self.parent = base
        self.base = base.base
        for name in ('parent_dimension', 'value_dimension', 'path_dimension', 'vectorizer',
                     'single_char_slice', 'structural_slice'):
            setattr(self, name, getattr(base, name))
        self.prefix_dimension = base.structural_slice.stop
        self.context_slice = slice(self.prefix_dimension, self.prefix_dimension + CONTEXT_DIMENSION)
        self.numeric_slice = slice(self.context_slice.stop, self.context_slice.stop + NUMERIC_DIMENSION)
        self.dimension = self.numeric_slice.stop
        self.hasher = HashingVectorizer(analyzer=_identity, n_features=CONTEXT_DIMENSION,
                                        alternate_sign=False, norm=None, lowercase=False,
                                        dtype=np.float32)
        self._names_cache = None

    def _prepare(self, texts):
        rows = [parse_feature_input(text) for text in texts]
        contexts = [extract_context(row) for row in rows]
        clean = [json.dumps(row, ensure_ascii=False, separators=(',', ':')) for row in rows]
        return clean, contexts

    def transform(self, texts):
        texts = list(texts)
        if not texts:
            result = sparse.csr_matrix((0, self.dimension), dtype=np.float32)
            return result, result
        blocks = []
        for start in range(0, len(texts), TRANSFORM_BATCH_SIZE):
            blocks.append(self._transform_chunk(texts[start:start + TRANSFORM_BATCH_SIZE]))
        result = sparse.vstack(blocks, format='csr', dtype=np.float32)
        return result, result

    def _transform_chunk(self, texts):
        clean, contexts = self._prepare(texts)
        prefix, _ = self.parent.transform(clean)
        if prefix.shape[1] != self.prefix_dimension:
            raise ValueError('Frozen prefix dimension changed')
        hashed = self.hasher.transform(context_tokens(context) for context in contexts).tocsr()
        hashed = normalize(hashed, norm='l2', copy=False) * CONTEXT_SCALE
        numeric = sparse.csr_matrix(np.asarray([numeric_values(c) for c in contexts], dtype=np.float32).reshape(len(contexts), NUMERIC_DIMENSION))
        numeric = normalize(numeric, norm='l2', copy=False) * NUMERIC_SCALE
        result = sparse.hstack([prefix, hashed, numeric], format='csr', dtype=np.float32)
        return result

    def fit_transform(self, texts):
        return self.transform(texts)

    def get_feature_names_out(self):
        if self._names_cache is None:
            names = []
            for branch in ('values', 'path'):
                vectorizer = getattr(self.base, branch + '_vectorizer', None)
                if vectorizer is not None:
                    names.extend(branch + ':' + str(v) for v in vectorizer.get_feature_names_out())
            names.extend('method:' + m for m in METHODS)
            names.extend('short_ASCII:' + repr(chr(i)) if i < 128 else 'short_Unicode_hash_bucket:' + str(i - 128) for i in range(384))
            names.extend('structure:' + name for name in STRUCTURAL_NAMES)
            if len(names) != self.prefix_dimension:
                raise ValueError('Frozen prefix feature names do not match dimensions')
            names.extend('context_hash_bucket:' + str(i) for i in range(CONTEXT_DIMENSION))
            names.extend('syntax:' + name for name in NUMERIC_NAMES)
            self._names_cache = np.asarray(names, dtype=object)
            self._names_cache.flags.writeable = False
        return self._names_cache

    def diagnostics(self, texts):
        clean, contexts = self._prepare(texts)
        matrix, _ = self.transform(clean)
        old = self.parent.diagnostics(clean)
        for i, (item, context) in enumerate(zip(old, contexts)):
            item.update({'json_key_records': context['stats'].get('json_key_records', 0),
                         'json_type_records': context['stats'].get('json_type_records', 0),
                         'context_channels': list(context['stats']['channels']),
                         'context_hash_features_nnz': int(matrix[i, self.context_slice].nnz),
                         'numeric_syntax_features_nnz': int(matrix[i, self.numeric_slice].nnz),
                         'duplicate_json_keys': context['stats'].get('duplicate_keys', 0),
                         'parse_errors': list(context['errors']), 'prefix_dimension': self.prefix_dimension,
                         'total_dimension': self.dimension,
                         'context_note': 'Typed syntax and provenance-free field associations; not backend semantics or error probability.'})
        return old
