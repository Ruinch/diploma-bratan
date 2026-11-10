"""Collect controlled synthetic inert POSTs; never call third-party targets."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sqlite3
import threading
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .fixture import make_server, extract

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/sources/json_context_v14_20261104/normal'
RELEASE = ROOT / 'data/releases/json_context_v14_20261104'
AUDIT = ROOT / 'audits/json_context_v14_20261104/normal'
STATE = ROOT / 'data/local_sessions/normal_context_v14_20261104_001'
sha = lambda raw: hashlib.sha256(raw).hexdigest()
canonical = lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []
        self.text = []
    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, tuple(attrs)))
    def handle_endtag(self, tag):
        self.tags.append(('/' + tag, ()))
    def handle_data(self, data):
        self.text.append(data)


def main():
    for directory in (SOURCE, RELEASE, STATE.parent):
        if directory.resolve(strict=True) != directory:
            raise ValueError('Physical directory required: ' + str(directory))
    if AUDIT.exists() or STATE.exists() or (RELEASE / 'normal_candidates.jsonl').exists():
        raise ValueError('Write-once normal source/audit/state required')
    AUDIT.mkdir()
    STATE.mkdir()
    source_manifest = json.loads((SOURCE / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    if sha((SOURCE / 'CONTENT_UNITS.jsonl').read_bytes()) != source_manifest['content_units_sha256']:
        raise ValueError('Source excerpt hash changed')
    units = [json.loads(line) for line in (SOURCE / 'CONTENT_UNITS.jsonl').read_text(encoding='utf-8').splitlines()]
    planned = []
    for unit in units:
        # Both API formats accept code and plain text through exactly the same sink.
        for variant in ('code_excerpt', 'plain_matched_control'):
            content = unit['content'] if variant == 'code_excerpt' else (
                'Project notebook entry ' + unit['id'] + '. The sample is retained as a reference for the next documentation update.')
            for route in ('/api/notes', '/api/snippets', '/api/revisions'):
                if route == '/api/notes':
                    body = canonical({'title': 'Notebook ' + unit['id'], 'content': content})
                    kind = 'application/json'
                elif route == '/api/snippets':
                    body = canonical({'filename': 'reference-' + unit['id'].replace(':', '-') + '.txt', 'source': content})
                    kind = 'application/json'
                else:
                    body = urlencode({'summary': 'Reference ' + unit['id'], 'value': content})
                    kind = 'application/x-www-form-urlencoded'
                planned.append({'unit': unit, 'variant': variant, 'method': 'POST',
                                'url': route, 'body': body, 'content_type': kind, 'expected': content})
    code = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes())
            for p in Path(__file__).parent.glob('*.py')}
    plan = {'schema': 'normal-context-controlled-inert-plan-1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'rows': len(planned),
        'content_units': len(units), 'source_projects': 4, 'fixture_applications': 1,
        'source_manifest_sha256': sha((SOURCE / 'SOURCE_MANIFEST.json').read_bytes()),
        'planned_rows_sha256': sha(canonical(planned).encode('utf-8')), 'code_sha256': code,
        'scope': 'Constructed HTTP to a new inert local fixture only; no upstream HTTP capture, no arbitrary universal normal label.'}
    (AUDIT / 'PROTOCOL.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    server = make_server(STATE / 'inert.sqlite3')
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    candidates = []
    evidence = []
    checks = []
    try:
        for index, item in enumerate(planned, 1):
            raw = item['body'].encode('utf-8')
            request = Request(f'http://127.0.0.1:{port}' + item['url'], data=raw,
                              headers={'Content-Type': item['content_type']})
            with urlopen(request, timeout=10) as response:
                status = response.status
                created = json.load(response)
            with urlopen(f'http://127.0.0.1:{port}/records/' + str(created['id']), timeout=10) as response:
                read_status = response.status
                saved = json.load(response)
            parser = TextOnly()
            parser.feed(saved['escaped_pre_html'])
            with sqlite3.connect(STATE / 'inert.sqlite3') as con:
                count = con.execute('SELECT count(*) FROM records').fetchone()[0]
                dbrow = con.execute('SELECT route,content FROM records WHERE id=?', (created['id'],)).fetchone()
            flags = {'created201': status == 201, 'readback200': read_status == 200,
                     'stored_exact': saved['content'] == item['expected'],
                     'parameterized_db_exact': dbrow == (item['url'], item['expected']),
                     'one_row_each': count == index,
                     'escaped_only_pre': parser.tags == [('pre', ()), ('/pre', ())],
                     'escaped_text_exact': ''.join(parser.text) == item['expected'],
                     'client_raw_decode_exact': extract(item['url'], item['body'], item['content_type']) == item['expected']}
            if not all(flags.values()):
                raise AssertionError({'index': index, 'flags': flags})
            unit = item['unit']
            # Module-format duplicates in Node docs share one logical family.
            unit_number = int(unit['id'].split(':')[1])
            logical = (unit_number - 1) // 2 + 1 if unit['source_id'] == 'node' else unit_number
            family = f'normal-doc:{unit["source_id"]}:{logical:02d}'
            identity = {'method': item['method'], 'url': item['url'], 'body': item['body']}
            candidates.append(dict(identity, id=f'normal-context-v14:{index:04d}', input_unit='http', label='normal',
                group_id='normal-doc-source:' + unit['source_id'] + ':' + sha(unit['source_path'].encode())[:12],
                family_id=family, application='controlled_inert_notes_fixture_v14',
                application_component='normal-context-v14:single_fixture_single_session',
                source='controlled_fixture_with_licensed_documentation', source_content_id=unit['id'],
                source_content_sha256=unit['content_sha256'], label_status='controlled_synthetic_inert_normal_candidate',
                representation_status='observed_local_fixture_synthetic_HTTP',
                body_origin='synthetic_body_with_licensed_code_or_matched_plain_control',
                reliability_tier='scenario_only_low', wire_not_observed=True, upstream_wire_observed=False,
                local_fixture_wire_observed=True, local_content_type=item['content_type'],
                source_project=unit['source_id'], source_commit=unit['source_commit'],
                source_url=unit['source_url'], source_sha256=unit['source_sha256'], source_license=unit['license'],
                provenance={'URLs': [unit['source_url']], 'source_sha256': unit['source_sha256'],
                            'evidence_id': index, 'fixture_code_sha256': code},
                label_basis='Legitimate documentation storage in a controlled inert fixture; exact parameterized storage and escaped text readback observed. No universal safety claim.',
                variant_kind=item['variant'], input_sha256=sha(canonical(identity).encode('utf-8')),
                fit_admitted=False, role=None, successful_exploitation_observed=False,
                independent_human_annotation=False))
            evidence.append({'index': index, 'content_unit': unit['id'], 'variant': item['variant'],
                             'request': identity, 'request_utf8_sha256': sha(raw),
                             'content_type': item['content_type'], 'create': created,
                             'readback': saved, 'flags': flags})
            checks.extend({'name': f'{index}:{name}', 'pass': value} for name, value in flags.items())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    # The fixture is stopped before release; raw evidence remains private local data.
    with (RELEASE / 'normal_candidates.jsonl').open('x', encoding='utf-8') as stream:
        for row in candidates:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n')
    (STATE / 'EVIDENCE_PRIVATE.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest = {'schema': 'normal-context-controlled-candidates-v14-1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'rows': len(candidates),
        'label_counts': dict(Counter(row['label'] for row in candidates)),
        'format_counts': dict(Counter(row['local_content_type'] for row in candidates)),
        'variant_counts': dict(Counter(row['variant_kind'] for row in candidates)),
        'source_project_counts': dict(Counter(row['source_project'] for row in candidates)),
        'unique_source_excerpts': len(units), 'logical_families': len({r['family_id'] for r in candidates}),
        'source_file_groups': len({r['group_id'] for r in candidates}), 'fixture_applications': 1,
        'dependence_components': 1, 'rows_sha256': sha((RELEASE / 'normal_candidates.jsonl').read_bytes()),
        'evidence_sha256': sha((STATE / 'EVIDENCE_PRIVATE.json').read_bytes()),
        'protocol_sha256': sha((AUDIT / 'PROTOCOL.json').read_bytes()),
        'source_manifest_sha256': sha((SOURCE / 'SOURCE_MANIFEST.json').read_bytes()),
        'evidence_path': (STATE / 'EVIDENCE_PRIVATE.json').relative_to(ROOT).as_posix(),
        'code_sha256': code, 'fit_admitted': False, 'roles_assigned': False,
        'wire_note': 'Actual local controlled requests observed; upstream wire_not_observed=true because source examples were not HTTP requests.',
        'not_claimed': ['production traffic', 'multiple observed applications', 'independent human gold', 'universal normal label', 'new closed test', 'changed V13 model']}
    (RELEASE / 'NORMAL_MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (AUDIT / 'COLLECTION_CHECKS.json').write_text(json.dumps({'status': 'PASS', 'checks': len(checks), 'results': checks}, indent=2), encoding='utf-8')
    print(json.dumps({key: manifest[key] for key in ('rows', 'format_counts', 'logical_families', 'source_file_groups', 'fixture_applications')}))


if __name__ == '__main__':
    main()
