"""Fetch a fixed allowlist of upstream source text; no clone or source execution."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'data/sources/json_context_v14_20261104/dvga'
REPOSITORY = 'dolevf/Damn-Vulnerable-GraphQL-Application'
COMMIT = 'a961308c02d1fb462b192681c336b0739e432da7'
FILES = ('LICENSE.md', 'README.md', 'tests/common.py', 'tests/test_queries.py',
         'tests/test_mutations.py', 'tests/test_vulnerabilities.py',
         'core/views.py', 'core/helpers.py', 'core/models.py', 'core/security.py',
         'config.py', 'version.py')


def physical(path):
    path = Path(path).absolute()
    if not path.is_relative_to(ROOT):
        raise ValueError('Destination outside project')
    for node in (path, *[p for p in path.parents if p.is_relative_to(ROOT)]):
        if node.exists() and (node.is_symlink() or node.is_junction() or node.resolve() != node):
            raise ValueError('Linked destination: ' + str(node))
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def get(url, host, limit=2_000_000):
    if urlsplit(url).scheme != 'https' or urlsplit(url).netloc != host:
        raise ValueError('Only fixed passive GitHub hosts accepted')
    req = Request(url, headers={'User-Agent': 'diploma-passive-DVGA-source-review',
                               'Accept': 'application/vnd.github+json' if host == 'api.github.com' else 'text/plain'})
    with urlopen(req, timeout=30) as response:
        if urlsplit(response.geturl()).netloc != host:
            raise ValueError('Redirect outside source host')
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Source text budget exceeded')
    return data


def fetch():
    physical(SOURCE)
    if (SOURCE / 'SOURCE_MANIFEST.json').exists():
        raise ValueError('Preserve existing manifest; use check instead')
    tree_url = 'https://api.github.com/repos/' + REPOSITORY + '/git/trees/' + COMMIT + '?recursive=1'
    tree_bytes = get(tree_url, 'api.github.com')
    tree = json.loads(tree_bytes)
    if tree.get('sha') != COMMIT or tree.get('truncated'):
        raise ValueError('Exact complete commit tree required')
    blobs = {r['path']: r for r in tree['tree'] if r['type'] == 'blob'}
    previous = json.loads((ROOT / 'theory/request_context_v13_20261103/DATA_SOURCE_CANDIDATES.json').read_text(encoding='utf8'))
    old = next(s for s in previous['sources'] if s['id'] == 'dvga')
    if old['commit'] != COMMIT:
        raise ValueError('Prior reviewed commit differs')
    old_hashes = {f['path']: f['sha256'] for f in old['files']}
    records = []
    for name in FILES:
        url = 'https://raw.githubusercontent.com/' + REPOSITORY + '/' + COMMIT + '/' + name
        data = get(url, 'raw.githubusercontent.com')
        data.decode('utf8')
        git_sha = hashlib.sha1(b'blob ' + str(len(data)).encode('ascii') + b'\0' + data).hexdigest()
        if git_sha != blobs[name]['sha'] or len(data) != blobs[name]['size']:
            raise ValueError('Git blob integrity mismatch: ' + name)
        if name in old_hashes and sha(data) != old_hashes[name]:
            raise ValueError('Previously reviewed pinned text changed: ' + name)
        target = physical(SOURCE / 'source_text' / (name + '.txt'))
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(data)
        records.append({'upstream_path': name, 'url': url, 'git_blob_sha1': git_sha,
                        'sha256': sha(data), 'bytes': len(data),
                        'local_path': target.relative_to(ROOT).as_posix()})
    with (SOURCE / 'TREE_METADATA.json').open('xb') as stream:
        stream.write(tree_bytes)
    license_bytes = (SOURCE / 'source_text/LICENSE.md.txt').read_bytes()
    if not license_bytes.startswith(b'MIT License'):
        raise ValueError('Expected upstream MIT notice')
    with (SOURCE / 'LICENSE_UPSTREAM.txt').open('xb') as stream:
        stream.write(license_bytes)
    result = {'schema': 'dvga-passive-pinned-source-v14-1', 'repository': 'https://github.com/' + REPOSITORY,
              'commit': COMMIT, 'license': 'MIT', 'files': records,
              'tree_url': tree_url, 'tree_sha256': sha(tree_bytes),
              'source_text_not_executed': True, 'application_HTTP_requests': 0,
              'payload_URLs_fetched': False, 'candidate_admission': False}
    with (SOURCE / 'SOURCE_MANIFEST.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('DVGA_PINNED_TEXT_SAVED', len(records), COMMIT, flush=True)


def check():
    manifest = json.loads((physical(SOURCE) / 'SOURCE_MANIFEST.json').read_text(encoding='utf8'))
    if manifest['commit'] != COMMIT:
        raise ValueError('Unexpected DVGA commit')
    for record in manifest['files']:
        if sha(physical(ROOT / record['local_path']).read_bytes()) != record['sha256']:
            raise ValueError('Saved text changed: ' + record['upstream_path'])
    if sha((SOURCE / 'TREE_METADATA.json').read_bytes()) != manifest['tree_sha256']:
        raise ValueError('Tree metadata changed')
    if (SOURCE / 'LICENSE_UPSTREAM.txt').read_bytes() != (SOURCE / 'source_text/LICENSE.md.txt').read_bytes():
        raise ValueError('MIT notice differs')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fetch', 'check'))
    args = parser.parse_args()
    if args.stage == 'fetch':
        fetch()
    else:
        check()
        print('DVGA_PASSIVE_SOURCE_BINDINGS_PASS')
