"""Experiment custody and explicit research releases, using only the standard library.

Registries contain references, never copies of datasets or model weights.
No experiment executes code, trains a model, publishes files or deploys a service.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat

CONTRACT = 'http-classification/1'
CLASSES = ['normal', 'sqli', 'xss', 'command_injection', 'path_traversal']
ARCHIVED_MODEL = 'last-layer-laplace-20261110'
SLUG = re.compile(r'[a-z][a-z0-9]*(?:-[a-z0-9]+)*\Z')
SHA = re.compile(r'[a-f0-9]{64}\Z')


def read(path):
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def safe(root, name, *, exists=True):
    """Reject junctions at every ancestor before any read or write."""
    root = Path(os.path.abspath(root))
    if not isinstance(name, str) or '\\' in name or ':' in name:
        raise ValueError('Use a workspace-relative POSIX path')
    parts = PurePosixPath(name).parts
    if not parts or name.startswith('/') or any(p in ('.', '..', '.git', '.venv') for p in parts):
        raise ValueError('Invalid workspace path: ' + name)
    current = root
    for part in (None, *parts):
        if part is not None:
            current /= part
        if os.path.lexists(current):
            info = current.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
                raise ValueError('Linked paths are not writable/readable through this interface: ' + name)
    if exists and not current.exists():
        raise ValueError('Missing workspace file: ' + name)
    return current


def create_json(path, value):
    with path.open('xb') as stream:
        stream.write(encode(value))


def replace_json(path, value):
    temporary = path.with_name(path.name + '.pending')
    try:
        create_json(temporary, value)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


@contextmanager
def locked(root):
    lock = safe(root, 'experiments/.catalog.lock', exists=False)
    with lock.open('x', encoding='utf-8') as stream:
        stream.write('Workspace catalogue mutation in progress.\n')
    try:
        yield
    finally:
        lock.unlink()


def identifier(value):
    if not isinstance(value, str) or not SLUG.fullmatch(value):
        raise ValueError('Identifiers use lowercase words separated by hyphens')
    return value


def binding(root, path):
    item = safe(root, path)
    if not item.is_file():
        raise ValueError('Expected an artifact file: ' + path)
    return {'path': path, 'sha256': digest(item)}


def verify_binding(root, value):
    if not isinstance(value, dict) or not isinstance(value.get('sha256'), str) or not SHA.fullmatch(value['sha256']):
        raise ValueError('Artifact requires path and SHA-256')
    actual = binding(root, value['path'])
    if actual != value:
        raise ValueError('Artifact checksum mismatch: ' + value['path'])
    return actual


def experiment_create(root, slug, date_text, title):
    identifier(slug)
    parsed = date.fromisoformat(date_text)
    if parsed.isoformat() != date_text:
        raise ValueError('Use YYYY-MM-DD')
    run_id = parsed.strftime('%Y%m%d') + '-' + slug
    folder = 'experiments/' + run_id
    locations = {'experiment': folder, 'model': 'models/' + run_id,
                 'audit': 'audits/' + run_id, 'sources': 'data/sources/' + run_id,
                 'data_release': 'data/releases/' + run_id}
    if not isinstance(title, str) or not title.strip():
        raise ValueError('Experiment title is required')
    with locked(root):
        catalog_path = safe(root, 'experiments/catalog.json')
        catalog = read(catalog_path)
        if run_id in catalog['experiments']:
            raise ValueError('Experiment already registered; use a distinct descriptive slug')
        for name in locations.values():
            if safe(root, name, exists=False).exists():
                raise ValueError('Destination already exists: ' + name)
        path = safe(root, folder, exists=False)
        path.mkdir()
        descriptor = {'schema': 'webattack.experiment/1', 'id': run_id, 'title': title.strip(),
                      'created_on': date_text, 'state': 'draft', 'locations': locations}
        create_json(path / 'experiment.json', descriptor)
        protocol = read(safe(root, 'experiments/_template/protocol.json'))
        protocol['experiment_id'] = run_id
        create_json(path / 'protocol.json', protocol)
        for name in ('metrics', 'figures', 'reports'):
            (path / name).mkdir()
        (path / 'README.md').write_text(
            '# ' + title.strip() + '\n\n' +
            'State: draft. No fitting or evaluation has been performed.\n\n' +
            'Complete protocol.json before freezing; record the question, comparison, data roles,\n'
            'source hashes, selection rule and review policy. See ../WORKFLOW.md.\n\n' +
            'Locations are reserved in experiment.json. Create source/model/audit directories\n'
            'only when needed; do not write results into an archived release or alias.\n', encoding='utf-8')
        catalog['experiments'][run_id] = {'title': title.strip(), 'descriptor': folder + '/experiment.json'}
        replace_json(catalog_path, catalog)
    return descriptor


def experiment(root, run_id):
    entry = read(safe(root, 'experiments/catalog.json'))['experiments'][run_id]
    return read(safe(root, entry['descriptor'])), entry


def validate_protocol(root, run_id):
    desc, entry = experiment(root, run_id)
    if desc['schema'] != 'webattack.experiment/1' or desc['id'] != run_id:
        raise ValueError('Experiment identity mismatch')
    if desc.get('archived'):
        verify_binding(root, desc['protocol'])
        verify_binding(root, desc['scientific_seal'])
        return {'id': run_id, 'state': 'archived', 'descriptor': entry['descriptor']}
    base = str(PurePosixPath(entry['descriptor']).parent)
    protocol = read(safe(root, base + '/protocol.json'))
    if protocol.get('schema') != 'webattack.protocol/1' or protocol.get('experiment_id') != run_id:
        raise ValueError('Protocol identity mismatch')
    for key in ('question', 'method', 'comparison_plan', 'selection_rule', 'decision_policy', 'evaluation_role'):
        if not isinstance(protocol.get(key), str) or not protocol[key].strip():
            raise ValueError('Complete protocol field: ' + key)
    if protocol['evaluation_role'] not in ('development', 'held_out'):
        raise ValueError('Declare development or held_out evaluation explicitly')
    if not isinstance(protocol.get('seeds'), list) or not protocol['seeds'] or any(type(x) is not int for x in protocol['seeds']):
        raise ValueError('Declare integer random seeds')
    if protocol.get('input_contract') != CONTRACT:
        raise ValueError('Unsupported input contract')
    if not protocol.get('data_manifests') or not protocol.get('source_files'):
        raise ValueError('Bind admitted data manifests and implementation files before freezing')
    for item in [*protocol['data_manifests'], *protocol['source_files']]:
        verify_binding(root, item)
    return {'id': run_id, 'state': desc['state'], 'protocol': base + '/protocol.json'}


def experiment_freeze(root, run_id):
    with locked(root):
        info = validate_protocol(root, run_id)
        if info['state'] != 'draft':
            raise ValueError('Only a draft protocol can be frozen')
        p = safe(root, info['protocol'])
        protocol = read(p)
        lock = {'schema': 'webattack.protocol-lock/1', 'experiment_id': run_id,
                'protocol': binding(root, info['protocol']),
                'data_manifests': protocol['data_manifests'], 'source_files': protocol['source_files'],
                'meaning': 'Bytes fixed before new fitting; this is not scientific approval or proof of blinding.'}
        create_json(p.with_name('protocol.lock.json'), lock)
        desc, entry = experiment(root, run_id)
        desc['state'] = 'protocol_frozen'
        replace_json(safe(root, entry['descriptor']), desc)
    return lock


def experiment_check(root, run_id):
    info = validate_protocol(root, run_id)
    if info['state'] == 'archived':
        return info
    p = safe(root, info['protocol']).with_name('protocol.lock.json')
    if info['state'] == 'draft':
        return info
    lock = read(p)
    if lock.get('experiment_id') != run_id:
        raise ValueError('Protocol lock identity mismatch')
    for item in [lock['protocol'], *lock['data_manifests'], *lock['source_files']]:
        verify_binding(root, item)
    return {**info, 'lock_verified': True}


def model_register(root, manifest_path):
    record = model_check(root, manifest_path)
    with locked(root):
        catalog_path = safe(root, 'models/catalog.json')
        catalog = read(catalog_path)
        if record['id'] in catalog['models']:
            raise ValueError('Model identifier already exists; immutable candidates cannot be replaced')
        catalog['models'][record['id']] = binding(root, manifest_path)
        replace_json(catalog_path, catalog)
    return {'registered': record['id'], 'active_release_changed': False}


def model_check(root, manifest_path):
    record = read(safe(root, manifest_path))
    identifier(record['id'])
    if not manifest_path.startswith('models/') or record.get('schema') != 'webattack.model/1':
        raise ValueError('Use a model manifest under models/')
    if manifest_path != 'models/' + record['id'] + '/model.json':
        raise ValueError('Model manifests belong in models/<model-id>/model.json')
    if record.get('input_contract') != CONTRACT or record.get('class_order') != CLASSES:
        raise ValueError('Model input/class contract differs from the product contract')
    if not isinstance(record.get('display_name'), str) or not record['display_name'].strip():
        raise ValueError('Model display name is required')
    if record.get('archived') and (record['id'] != ARCHIVED_MODEL or record.get('experiment_id') != 'shared-map-laplace-20261110'):
        raise ValueError('Only the recorded baseline may use the archived protocol exemption')
    # Adapters are code-reviewed Python implementations, never executable strings in JSON.
    if not isinstance(record.get('adapter'), str) or not SLUG.fullmatch(record['adapter']):
        raise ValueError('Adapter identifier is required')
    if not record.get('artifacts'):
        raise ValueError('Model artifacts cannot be empty')
    for item in record['artifacts']:
        verify_binding(root, item)
    info = experiment_check(root, record['experiment_id'])
    if not record.get('archived') and info['state'] != 'protocol_frozen':
        raise ValueError('A candidate must reference a verified frozen protocol')
    return record


def registered_model(root, model_id):
    entry = read(safe(root, 'models/catalog.json'))['models'][model_id]
    verify_binding(root, entry)
    return model_check(root, entry['path']), entry


def release_create(root, release_id, model_id, validation_path):
    identifier(release_id)
    model, entry = registered_model(root, model_id)
    validation = read(safe(root, validation_path))
    if validation.get('schema') != 'webattack.validation/1' or validation.get('scope') != 'offline_research' or not validation.get('evidence'):
        raise ValueError('Use a research validation receipt with bound evidence')
    for item in validation['evidence']:
        verify_binding(root, item)
    if (validation.get('model_id') != model_id or validation.get('model_manifest_sha256') != entry['sha256']
            or validation.get('passed') is not True):
        raise ValueError('Validation must pass for this exact model manifest')
    for name in ('contract', 'artifact_integrity', 'behavior_comparison'):
        if validation.get('checks', {}).get(name) is not True:
            raise ValueError('Missing release validation: ' + name)
    if not adapter_available(model):
        raise ValueError('Implement and review the model adapter before making a research release')
    release = {'schema': 'webattack.release/1', 'id': release_id, 'model_id': model_id,
               'model_manifest': entry, 'validation': binding(root, validation_path),
               'scope': 'offline_research', 'automatic_blocking': False}
    with locked(root):
        path = safe(root, 'apps/research_cli/releases/' + release_id + '.json', exists=False)
        create_json(path, release)
    return {'release': release_id, 'active_release_changed': False}


def adapter_available(model):
    from .adapters import supports
    return supports(model)


def release_check(root, release_id=None):
    if release_id is None:
        pointer = read(safe(root, 'apps/research_cli/active.json'))
        if pointer.get('schema') != 'webattack.active/1':
            raise ValueError('Invalid active release pointer')
        verify_binding(root, pointer['release'])
        release = read(safe(root, pointer['release']['path']))
    else:
        identifier(release_id)
        release = read(safe(root, 'apps/research_cli/releases/' + release_id + '.json'))
        if release.get('id') != release_id:
            raise ValueError('Release filename and identifier differ')
    if release.get('schema') != 'webattack.release/1' or release.get('scope') != 'offline_research' or release.get('automatic_blocking') is not False:
        raise ValueError('Only an explicit offline research release is supported')
    verify_binding(root, release['model_manifest'])
    verify_binding(root, release['validation'])
    model, entry = registered_model(root, release['model_id'])
    validation = read(safe(root, release['validation']['path']))
    if validation.get('schema') != 'webattack.validation/1' or validation.get('scope') != 'offline_research' or not validation.get('evidence'):
        raise ValueError('Invalid research validation receipt')
    for item in validation['evidence']:
        verify_binding(root, item)
    if entry != release['model_manifest'] or validation.get('model_manifest_sha256') != entry['sha256'] or validation.get('model_id') != model['id'] or validation.get('passed') is not True:
        raise ValueError('Release validation or catalog changed')
    if any(validation.get('checks', {}).get(k) is not True for k in ('contract', 'artifact_integrity', 'behavior_comparison')) or not adapter_available(model):
        raise ValueError('Release adapter or evidence is unavailable')
    return release, model


def release_activate(root, release_id):
    with locked(root):
        release, _ = release_check(root, release_id)
        path = 'apps/research_cli/releases/' + release['id'] + '.json'
        replace_json(safe(root, 'apps/research_cli/active.json'),
                     {'schema': 'webattack.active/1', 'release': binding(root, path)})
    return {'active_release': release['id'], 'scope': 'offline_research', 'deployed': False}
