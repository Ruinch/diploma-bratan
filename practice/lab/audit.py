"""Validate private capture identity, blind queue and provisional class coverage."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

LABELS = {'normal', 'sqli', 'xss', 'command_injection', 'path_traversal'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def audit(directory):
    directory = Path(directory)
    records = [json.loads(line) for line in (directory / 'oracle_records.jsonl').read_text(encoding='utf-8').splitlines()]
    queue = [json.loads(line) for line in (directory / 'review_requests.jsonl').read_text(encoding='utf-8').splitlines()]
    intents = collections.defaultdict(set)
    for record in records:
        visible = [record['method'], record['url'], record['body']]
        expected = sha(json.dumps(visible, ensure_ascii=False, separators=(',', ':')).encode())
        if record['request_id'] != expected:
            raise ValueError('Request identity checksum mismatch')
        if record['generator_intent'] not in LABELS:
            raise ValueError('Unknown provisional class')
        if record['label_status'] != 'provisional_human_review_pending':
            raise ValueError('Collector may not assert independent human labels')
        intents[expected].add(record['generator_intent'])
    if any(len(labels) > 1 for labels in intents.values()):
        raise ValueError('Conflicting generator intent for identical visible requests')
    if any(set(row) != {'request_id', 'method', 'url', 'body'} for row in queue):
        raise ValueError('Blind review queue leaks metadata or oracle labels')
    if len({row['request_id'] for row in queue}) != len(queue):
        raise ValueError('Blind review queue has duplicate requests')
    if {row['request_id'] for row in queue} != set(intents):
        raise ValueError('Blind queue and hidden capture do not match')
    counts = collections.Counter(next(iter(labels)) for labels in intents.values())
    coverage = {}
    for label in sorted(LABELS):
        subset = [r for r in records if r['generator_intent'] == label]
        coverage[label] = {'applications': sorted({r['app'] for r in subset}),
                           'collector_families': sorted({r['app'] + ':' + r['family'] for r in subset})}
    return {'raw_requests': len(records), 'unique_visible_requests': len(queue),
            'unique_by_provisional_class': dict(counts), 'coverage': coverage,
            'private_file_sha256': {name: sha((directory / name).read_bytes())
                                    for name in ['oracle_records.jsonl', 'review_requests.jsonl']},
            'independent_human_reviews_complete': False,
            'training_ready': False,
            'blocked_reasons': ['Independent blinded human labels and adjudication pending.',
                                'Path traversal comes from one application and one recipe family.',
                                'Seed size and educational traffic do not establish deployment quality.',
                                'No untouched final application has been collected.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', type=Path, default=Path(__file__).resolve().parents[1] / 'derived' / 'lab')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = audit(args.capture)
    text = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    print(text)
