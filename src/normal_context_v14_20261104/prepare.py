"""Passive pinned documentation download and deterministic bounded extraction.

Only github.com first-party APIs/raw source are fetched. Downloaded examples
are text, never imported, executed, or used to contact URLs they contain.
"""
from __future__ import annotations
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/sources/json_context_v14_20261104/normal'
SOURCES = (
    ('postgres', 'postgres/postgres', 'master', 'COPYRIGHT', 'PostgreSQL', 'doc/src/sgml/queries.sgml'),
    ('python', 'python/cpython', 'main', 'LICENSE', 'PSF-2.0 AND 0BSD (documentation examples)', 'Doc/library/sqlite3.rst'),
    ('node', 'nodejs/node', 'main', 'LICENSE', 'MIT (Node.js-owned documentation)', 'doc/api/child_process.md'),
    ('mdn', 'mdn/dom-examples', 'main', 'LICENSE', 'CC0-1.0', None),
)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def get(url):
    if not url.startswith(('https://api.github.com/', 'https://raw.githubusercontent.com/')):
        raise ValueError('Passive first-party GitHub metadata/raw sources only')
    with urlopen(Request(url, headers={'User-Agent': 'DiplomaPassiveSourceAudit/1.0'}), timeout=30) as response:
        raw = response.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError('Source download budget exceeded')
    return raw


def main():
    if OUT.exists():
        raise ValueError('Write-once new physical source directory required')
    if OUT.parent.resolve(strict=True) != OUT.parent:
        raise ValueError('Physical parent required')
    OUT.mkdir()
    registry = []
    units = []
    for sid, repo, branch, license_name, license_id, source_path in SOURCES:
        folder = OUT / sid
        folder.mkdir()
        meta = get(f'https://api.github.com/repos/{repo}/commits/{branch}')
        (folder / 'COMMIT.json').write_bytes(meta)
        commit = json.loads(meta)['sha']
        record = {'source_id': sid, 'repo': repo, 'commit': commit, 'license': license_id,
                  'files': {}, 'upstream_HTTP_wire_observed': False}
        def save(path):
            url = f'https://raw.githubusercontent.com/{repo}/{commit}/{path}'
            raw = get(url)
            name = path.replace('/', '__')
            (folder / name).write_bytes(raw)
            record['files'][path] = {'url': url, 'sha256': digest(raw), 'bytes': len(raw),
                                     'local': (folder / name).relative_to(ROOT).as_posix()}
            return raw.decode('utf-8')
        save(license_name)
        candidates = []
        if sid == 'postgres':
            source = save(source_path)
            for match in re.finditer(r'<programlisting(?:\s[^>]*)?>(.*?)</programlisting>', source, re.S):
                content = html.unescape(re.sub(r'</?[^>]+>', '', match.group(1))).strip()
                if 25 <= len(content) <= 900 and re.search(r'\bSELECT\b', content, re.I):
                    candidates.append((source_path, content, source[:match.start()].count('\n') + 1))
        elif sid == 'python':
            source = save(source_path)
            lines = source.splitlines()
            for index, line in enumerate(lines):
                if re.match(r'\s*>>> ', line):
                    content = re.sub(r'^\s*>>> ', '', line)
                    continuation = index + 1
                    while continuation < len(lines) and re.match(r'\s*\.\.\. ', lines[continuation]):
                        content += '\n' + re.sub(r'^\s*\.\.\. ', '', lines[continuation])
                        continuation += 1
                    if 25 <= len(content) <= 900 and re.search(r'\b(SELECT|INSERT|UPDATE|DELETE|CREATE|execute)\b', content, re.I):
                        candidates.append((source_path, content, index + 1))
        elif sid == 'node':
            source = save(source_path)
            for match in re.finditer(r'```(?:js|cjs|mjs|javascript)\n(.*?)\n```', source, re.S):
                content = match.group(1).strip()
                if 25 <= len(content) <= 1000 and re.search(r'\b(exec|spawn|shell|execFile)\b', content):
                    candidates.append((source_path, content, source[:match.start()].count('\n') + 2))
        else:
            raw_tree = get(f'https://api.github.com/repos/{repo}/git/trees/{commit}?recursive=1')
            (folder / 'TREE.json').write_bytes(raw_tree)
            tree = json.loads(raw_tree)
            if tree.get('truncated'):
                raise ValueError('Truncated source tree')
            paths = sorted(item['path'] for item in tree['tree'] if item['type'] == 'blob'
                           and item['path'].endswith('.html') and 150 <= item.get('size', 0) <= 2200)
            # Prefer code-bearing HTML teaching examples; no browser/load/execution.
            for path in paths:
                source = save(path)
                if '<script' in source.lower() or '<form' in source.lower():
                    candidates.append((path, source.strip(), 1))
                if len(candidates) >= 8:
                    break
        unique = []
        used = set()
        for path, content, line in candidates:
            fingerprint = digest(content.encode('utf-8'))
            if fingerprint in used or re.search(r'SELECT\s+\*\s+FROM\s+users', content, re.I):
                continue
            used.add(fingerprint)
            unique.append((path, content, line, fingerprint))
            if len(unique) == 8:
                break
        if len(unique) < 8:
            raise ValueError('Insufficient independent excerpt units for ' + sid + ': ' + str(len(unique)))
        for index, (path, content, line, fingerprint) in enumerate(unique, 1):
            units.append({'id': f'{sid}:{index:02d}', 'source_id': sid, 'source_repo': repo,
                'source_commit': commit, 'source_path': path, 'source_line_start': line,
                'source_url': f'https://github.com/{repo}/blob/{commit}/{path}#L{line}',
                'source_sha256': record['files'][path]['sha256'], 'license': license_id,
                'content': content, 'content_sha256': fingerprint,
                'status': 'licensed_source_excerpt_not_HTTP_not_label', 'wire_not_observed': True})
        record['selected_content_units'] = len(unique)
        registry.append(record)
    # Deliberately not tied to any model output or user adversarial example.
    with (OUT / 'CONTENT_UNITS.jsonl').open('x', encoding='utf-8') as stream:
        for unit in units:
            stream.write(json.dumps(unit, ensure_ascii=False, sort_keys=True) + '\n')
    manifest = {'schema': 'normal-context-passive-sources-v14-1',
        'created_at_utc': datetime.now(timezone.utc).isoformat(), 'sources': registry,
        'content_units': len(units), 'source_projects': len(registry),
        'content_units_sha256': digest((OUT / 'CONTENT_UNITS.jsonl').read_bytes()),
        'role': None, 'fit_admitted': False,
        'scope': 'Four licensed independent content projects; no HTTP traffic or application labels yet.'}
    (OUT / 'SOURCE_MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'sources': len(registry), 'content_units': len(units)}))


if __name__ == '__main__':
    main()
