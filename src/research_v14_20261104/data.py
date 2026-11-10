"""One-shot candidate admission; no model fitting, labels inferred from scores, or networking."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from time import time

from src.data_v9_20261103.common import (physical, protected_sources, load_human_requests,
                                        fingerprints, canonical, rows as iter_rows)
from src.research_v9_20261103 import runner as prior
from src.research_v9_20261103.features import values_for_audit
from src.research_v13_20261103.features import extract_context

ROOT = prior.ROOT
DATA = ROOT / 'data/releases/json_context_v14_20261104'
AUDIT = ROOT / 'audits/json_context_v14_20261104'
RUN = ROOT / 'experiments/json_context_v14_20261104'
MODEL = ROOT / 'models/http_v14_20261104'
sha, read, write = prior.sha, prior.read, prior.write
NORMAL = DATA / 'normal_candidates_r2.jsonl'
DVGA = DATA / 'dvga_candidates.jsonl'


def textsha(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest()


def input_digest(row):
    return textsha(prior.input_text(row))


def significant(value):
    norm = canonical(value)
    # Generic null, 1, user IDs, field names and tiny normal values are not ancestry.
    return len(norm) >= 24 and len(set(c for c in norm if c.isalpha())) >= 8


def feature_fingerprints(row):
    result = set()
    for value in values_for_audit(row):
        if significant(value):
            result.update(fingerprints(value).items())
    return result


def jsonl(path, values):
    with physical(path).open('x', encoding='utf8') as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')


def prepare():
    for folder in (DATA, AUDIT, RUN, MODEL, Path(__file__).parent):
        physical(folder, create=True)
    assert not (DATA / 'RELEASE_MANIFEST.json').exists(), 'Preserve released admission'
    binds = {NORMAL, DVGA, DATA / 'dvga_manifest.json', DATA / 'NORMAL_MANIFEST_R2.json'}
    normal_manifest = read(DATA / 'NORMAL_MANIFEST_R2.json')
    dvga_manifest = read(DATA / 'dvga_manifest.json')
    assert sha(DVGA) == dvga_manifest['candidate_file_sha256']
    assert sha(NORMAL) == normal_manifest['rows_sha256']
    for section in (normal_manifest['code_sha256'], dvga_manifest['source_files']):
        for p, h in section.items():
            assert sha(ROOT / p) == h, p
            binds.add(ROOT / p)
    for key, hash_key in (('evidence_path', 'evidence_sha256'), ('source_manifest_path', 'source_manifest_sha256'),
                          ('protocol_path', 'protocol_sha256')):
        p = ROOT / normal_manifest[key]
        assert sha(p) == normal_manifest[hash_key], key
        binds.add(p)
    dvga_source = ROOT / 'data/sources/json_context_v14_20261104/dvga/SOURCE_MANIFEST.json'
    assert sha(dvga_source) == dvga_manifest['source_manifest_sha256']
    binds.add(dvga_source)
    candidates = list(iter_rows(DVGA)) + list(iter_rows(NORMAL))
    assert len({r['id'] for r in candidates}) == len(candidates)
    for row in candidates:
        assert row['fit_admitted'] is False and row['role'] is None
        assert row['input_unit'] == 'http' and row['label'] in prior.CLASSES
        assert not row.get('label_gold') and not row.get('independent_human_annotation')
        extract_context({k: row[k] for k in ('method', 'url', 'body')})

    human, human_files = load_human_requests()
    protected = list(protected_sources())
    user_cases = ROOT / 'data/releases/request_context_v13_20261103/cases.jsonl'
    protected.extend([('human45', None), ('user28', user_cases)])
    binds.update(human_files)
    binds.add(user_cases)
    binds.update(p for _, p in protected if p is not None)
    binds.update(prior.role_path(r) for r in ('fit', 'fit_weak'))
    # Bind before processing, never modify any source, previous role or answer.
    before = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(binds)}
    write(AUDIT / 'ADMISSION_INPUTS.json', {'created_unix': time(), 'files': before})

    exact_index = defaultdict(set)
    value_index = defaultdict(set)
    family_rows = defaultdict(list)
    family = lambda r: ('dvga:' if r['source'] == 'dvga_published_tests' else 'normal:') + r['family_id']
    for row in candidates:
        f = family(row)
        family_rows[f].append(row)
        exact_index[input_digest(row)].add(f)
        for fp in feature_fingerprints(row):
            value_index[fp].add(f)
    exclude = defaultdict(set)
    witnesses = []
    counts = Counter()
    for fs in value_index.values():
        if any(f.startswith('dvga:') for f in fs):
            for f in fs:
                if f.startswith('normal:'):
                    exclude[f].add('cross_DVGA_source_ancestry')
    for anchor, path in protected:
        source = human if path is None else iter_rows(path)
        for row in source:
            counts[anchor] += 1
            matches = {(f, 'exact_request') for f in exact_index.get(input_digest(row), ())}
            for fp in feature_fingerprints(row):
                matches.update((f, 'protected_derived_' + fp[0]) for f in value_index.get(fp, ()))
            for f, why in matches:
                if why not in exclude[f]:
                    witnesses.append({'family': f, 'reason': why, 'anchor': anchor, 'anchor_id': row.get('id', row.get('case_id'))})
                exclude[f].add(why)
    # Exact duplicate old fit is not a new observation; conflicting canonical derived
    # values are not automatic cross-context label conflicts and are only described.
    old_fit_seen = {input_digest(r) for r in prior.load_rows('fit')}
    for digest, families in exact_index.items():
        if digest in old_fit_seen:
            for f in families:
                exclude[f].add('duplicate_old_fit_request')
    admitted = [r for r in candidates if family(r) not in exclude]
    # Do not turn a near-template collision among new families into cross-role leakage.
    parent = {family(r): family(r) for r in admitted}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    # Related syntax across two source examples remains one split component.
    # Entire DVGA is fit only; no attempt to split its operations across roles.
    for index in (exact_index, value_index):
        for fs in index.values():
            normal_fs = sorted(f for f in fs if f in parent and f.startswith('normal:'))
            for f in normal_fs[1:]:
                union(normal_fs[0], f)
    groups = defaultdict(list)
    for row in admitted:
        if row['source'] != 'dvga_published_tests':
            groups[find(family(row))].append(row)
    # Allocate whole connected content groups within each upstream project.
    # This is same-fixture content validation, not an application-independent test.
    by_source = defaultdict(list)
    for group, rr in groups.items():
        projects = sorted({r['source_project'] for r in rr})
        by_source['+'.join(projects)].append(group)
    normal_roles = {}
    ordered = []
    for source, fs in sorted(by_source.items()):
        fs.sort(key=lambda f: textsha('V14_ROLE_141104|' + f))
    while any(by_source.values()):
        for source in sorted(by_source):
            if by_source[source]:
                ordered.append(by_source[source].pop(0))
    cycle = ('selection', 'calibration', 'normal_evaluation', 'fit', 'fit', 'fit')
    # One global six-position cycle, interleaved source queues: exactly24/8/8/8
    # if48 connected units survive. No scoring or content-dependent assignment.
    for i, f in enumerate(ordered):
        normal_roles[f] = cycle[i % len(cycle)]
    outputs = defaultdict(list)
    seen = {}
    for row in admitted:
        is_dvga = row['source'] == 'dvga_published_tests'
        split_group = 'dvga_application:' + row['source_commit'] if is_dvga else find(family(row))
        role = 'fit' if is_dvga else normal_roles[split_group]
        digest = input_digest(row)
        if digest in seen:
            assert seen[digest] == (role, row['label']), 'Exact duplicate crosses role/label'
            continue
        seen[digest] = (role, row['label'])
        outputs[role].append(dict(row, candidate_original_group_id=row['group_id'],
                                  split_group_id=split_group, ancestry_family=family(row),
                                  role=role, fit_admitted=role == 'fit',
                                  reliability=.25 if is_dvga else .10,
                                  release_status='admitted_limited_supplement_not_gold'))
    assert all(outputs[r] for r in ('fit', 'selection', 'calibration', 'normal_evaluation'))
    role_groups = {role: {r['split_group_id'] for r in rr} for role, rr in outputs.items()}
    for role, gs in role_groups.items():
        for other, hs in role_groups.items():
            assert role == other or not gs & hs
    entries = {}
    for role, rr in outputs.items():
        path = DATA / ('new_' + role + '.jsonl')
        jsonl(path, rr)
        entries[role] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path), 'rows': len(rr),
                         'classes': dict(Counter(r['label'] for r in rr)),
                         'content_split_groups': len(role_groups[role]),
                         'ancestry_families': len({r['ancestry_family'] for r in rr})}
    write(AUDIT / 'EXCLUSIONS.json', {'excluded_families': {k: sorted(v) for k, v in exclude.items()},
                                    'candidate_rows': len(candidates), 'admitted_unique': sum(e['rows'] for e in entries.values()),
                                    'protected_counts': dict(counts), 'witnesses': witnesses,
                                    'significance': 'NFKC/decoded long value >=24chars and>=8distinct alphabetic chars; whole ancestry exclusion',
                                    'limits': 'Proxy matching cannot prove absence of all semantic overlap; null/1/short IDs excluded from ancestry'})
    manifest = {'schema': 'v14-limited-supplement-1', 'created_unix': time(), 'roles': entries,
                'inputs': before, 'exclusion_receipt_sha256': sha(AUDIT / 'EXCLUSIONS.json'),
                'old_roles': {r: {'path': prior.role_path(r).relative_to(ROOT).as_posix(), 'sha256': sha(prior.role_path(r))}
                              for r in ('fit', 'fit_weak', 'selection', 'calibration', 'evaluation')},
                'new_applications': ['one DVGA source/test specification', 'one own inert notes fixture'],
                'not_independent_app_validation': True,
                'normal_split': 'score-blind fixed hash+cycle within upstream source, whole content fingerprint components; same fixture',
                'normal_content_groups_after_coalescing': len(groups),
                'DVGA_source_app_whole_fit': True, 'protected_user_cases_used_in_fit': False,
                'no_claim': ['independent second human', 'new attack success', 'fresh closed multiapp test', 'production normal safety', 'Bayesian superiority']}
    write(DATA / 'RELEASE_MANIFEST.json', manifest)
    assert all(sha(ROOT / p) == h for p, h in before.items())
    print('V14_DATA_RELEASED', {k: v['rows'] for k, v in entries.items()}, 'normal_groups', len(groups), flush=True)


def new_rows(role):
    release = read(DATA / 'RELEASE_MANIFEST.json')
    item = release['roles'][role]
    assert sha(ROOT / item['path']) == item['sha256']
    return list(iter_rows(ROOT / item['path']))


if __name__ == '__main__':
    prepare()
