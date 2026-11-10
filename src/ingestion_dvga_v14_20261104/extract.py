"""Static AST extraction of literal published GraphQL fixtures; never execute AST.

All emitted HTTP is explicitly source-derived JSON serialization, not observed
wire traffic. New data admission/role assignment is outside this module.
"""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from .fetch import ROOT, SOURCE, REPOSITORY, COMMIT, physical, check as check_sources

RELEASE = ROOT / 'data/releases/json_context_v14_20261104'
AUDIT = ROOT / 'audits/json_context_v14_20261104/dvga'
TEST_FILES = ('tests/test_queries.py', 'tests/test_mutations.py', 'tests/test_vulnerabilities.py')
NORMAL_TESTS = frozenset(('test_query_pastes', 'test_query_paste_by_id',
    'test_query_users', 'test_query_users_by_id', 'test_query_read_and_burn',
    'test_query_search_on_user_object', 'test_query_search_on_paste_object',
    'test_query_search_on_user_and_paste_object', 'test_query_pastes_with_limit',
    'test_query_pastes_with_fragments', 'test_mutation_createPaste',
    'test_mutation_editPaste', 'test_mutation_deletePaste', 'test_mutation_uploadPaste',
    'test_mutation_importPaste', 'test_mutation_createUser', 'test_mutation_createBurnPaste'))
ATTACK_TESTS = {'test_sql_injection': 'sqli', 'test_os_injection': 'command_injection'}
UNKNOWN = object()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def text(name):
    return (SOURCE / 'source_text' / (name + '.txt')).read_text(encoding='utf8')


def literal(node, environment):
    """Tiny evaluator for literal data only; never calls functions or attributes."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return environment.get(node.id, UNKNOWN)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = literal(node.left, environment), literal(node.right, environment)
        return left + right if isinstance(left, str) and isinstance(right, str) else UNKNOWN
    if isinstance(node, (ast.Dict, ast.List, ast.Tuple)):
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError, SyntaxError, MemoryError):
            return UNKNOWN
    return UNKNOWN


def helper_contract(common):
    module = ast.parse(common)
    functions = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == 'graph_query']
    if len(functions) != 1:
        raise ValueError('One explicit graph_query helper required')
    function = functions[0]
    returns = [n for n in ast.walk(function) if isinstance(n, ast.Return)]
    if len(returns) != 1 or not isinstance(returns[0].value, ast.Call):
        raise ValueError('Unsupported helper return')
    call = returns[0].value
    if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name) or (call.func.value.id, call.func.attr) != ('requests', 'post'):
        raise ValueError('Helper must explicitly use requests.post')
    if not call.args or not isinstance(call.args[0], ast.Name) or call.args[0].id != 'url':
        raise ValueError('Unsupported helper URL binding')
    kw = {k.arg: k.value for k in call.keywords}
    payload = kw.get('json')
    if not isinstance(payload, ast.Dict) or len(payload.keys) != 1 or not isinstance(payload.keys[0], ast.Name) or not isinstance(payload.values[0], ast.Name) or (payload.keys[0].id, payload.values[0].id) != ('operation', 'query'):
        raise ValueError('Helper must use json={operation:query}')
    arg_names = [a.arg for a in function.args.args]
    defaults = dict(zip(arg_names[-len(function.args.defaults):], function.args.defaults))
    operation = literal(defaults.get('operation'), {})
    headers = literal(defaults.get('headers'), {})
    if operation != 'query' or headers != {}:
        raise ValueError('Unexpected helper defaults')
    paths = {}
    for node in module.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Add) and isinstance(node.value.left, ast.Name) and node.value.left.id == 'URL' and isinstance(node.value.right, ast.Constant):
                path = node.value.right.value
                if isinstance(path, str) and path.startswith('/'):
                    paths[node.targets[0].id] = path
    if paths.get('GRAPHQL_URL') != '/graphql':
        raise ValueError('Exact supported /graphql path missing')
    return {'method': 'POST', 'paths': paths, 'default_operation': operation,
            'helper_lines': [function.lineno, function.end_lineno],
            'serialization': 'Canonical JSON chosen by ingestion; source explicitly specifies requests json= object, original wire bytes not captured.'}


def source_record(manifest, name, symbol=None, lines=None):
    found = next(r for r in manifest['files'] if r['upstream_path'] == name)
    return {'path': name, 'url': found['url'], 'sha256': found['sha256'],
            'git_blob_sha1': found['git_blob_sha1'], 'symbol': symbol, 'lines': lines}


def definition_node(source, class_name, function):
    tree = ast.parse(source)
    scope = tree.body
    if class_name:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef) and n.name == class_name).body
    return next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == function)


def sink_contract(manifest):
    views = text('core/views.py')
    helpers = text('core/helpers.py')
    sql = definition_node(views, 'Query', 'resolve_pastes')
    command = definition_node(views, 'ImportPaste', 'mutate')
    run = definition_node(helpers, None, 'run_cmd')
    sql_body = ast.get_source_segment(views, sql)
    cmd_body = ast.get_source_segment(views, command)
    run_body = ast.get_source_segment(helpers, run)
    if 'result.filter(text(' not in sql_body or '% (filter, filter)' not in sql_body:
        raise ValueError('Pinned SQL sink contract not recognized')
    if 'helpers.run_cmd' not in cmd_body or 'curl --insecure {url}' not in cmd_body or 'os.popen(cmd)' not in run_body:
        raise ValueError('Pinned command sink contract not recognized')
    return {'sqli': [source_record(manifest, 'core/views.py', 'Query.resolve_pastes', [sql.lineno, sql.end_lineno])],
            'command_injection': [source_record(manifest, 'core/views.py', 'ImportPaste.mutate', [command.lineno, command.end_lineno]),
                                  source_record(manifest, 'core/helpers.py', 'run_cmd', [run.lineno, run.end_lineno])]}, {'sqli': sql_body, 'command_injection': cmd_body + '\n' + run_body}


def assert_segments(source, function):
    return [{'lines': [n.lineno, n.end_lineno], 'expression': ast.get_source_segment(source, n)}
            for n in ast.walk(function) if isinstance(n, ast.Assert)]


def classify(name, assertions, query, sink_text):
    if name in NORMAL_TESTS:
        if not assertions:
            return None, 'ordinary_test_missing_assertions'
        return 'normal', 'Author ordinary functional-test intent; assertions express expected response/state only, not safety or observed traffic.'
    label = ATTACK_TESTS.get(name)
    joined = '\n'.join(a['expression'] for a in assertions)
    if label == 'sqli' and 'filter:' in query and 'pastes' in query and "'pastes'" in joined and '> 1' in joined and sink_text.get('sqli'):
        return label, 'Published test_sql_injection expects expanded paste result; source Query.resolve_pastes interpolates filter into SQL text. Not independently observed success.'
    if label == 'command_injection' and 'importPaste' in query and "'uid='" in joined and sink_text.get('command_injection'):
        return label, 'Published test_os_injection expects command-output marker; ImportPaste.mutate→run_cmd→os.popen source path supports injection attempt. Not observed execution.'
    return None, 'out_of_taxonomy_or_unverified_mechanism; test name or HTTP200 alone is insufficient'


def operation_family(query):
    # Descriptive root-field family, not a complete GraphQL parser.
    match = re.search(r'\{\s*([_A-Za-z][_0-9A-Za-z]*)', query)
    return match.group(1) if match else 'unparsed_root'


def parse_tests(source, path, contract, manifest, sinks, sink_text):
    module = ast.parse(source)
    functions = [n for n in module.body if isinstance(n, ast.FunctionDef) and n.name.startswith('test_')]
    last_definition = {n.name: n.lineno for n in functions}
    candidates, quarantined = [], []
    for function in functions:
        environment = {}
        assertions = assert_segments(source, function)
        for statement in function.body:
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                value = statement.value
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                resolved = literal(value, environment)
                for target in targets:
                    if isinstance(target, ast.Name):
                        environment[target.id] = resolved
            calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'graph_query']
            for call in calls:
                provenance = [source_record(manifest, path, function.name, [function.lineno, function.end_lineno]),
                              source_record(manifest, 'tests/common.py', 'graph_query', contract['helper_lines'])]
                base = {'source': 'dvga_published_tests', 'application': 'DVGA', 'source_commit': COMMIT,
                        'source_file': path, 'source_function': function.name, 'source_call_line': call.lineno,
                        'source_assertions': assertions, 'provenance': provenance,
                        'fit_admitted': False, 'role': None, 'label_gold': False,
                        'human_annotation': False, 'observed_execution': False}
                reasons = []
                if function.lineno != last_definition[function.name]:
                    reasons.append('shadowed_duplicate_function_definition')
                if isinstance(statement, (ast.If, ast.For, ast.While, ast.Try, ast.With)):
                    reasons.append('nonlinear_runtime_control_flow')
                if len(call.args) < 2 or not isinstance(call.args[0], ast.Name) or call.args[0].id not in contract['paths']:
                    reasons.append('unresolved_endpoint')
                    endpoint = None
                else:
                    endpoint = contract['paths'][call.args[0].id]
                    if endpoint != '/graphql':
                        reasons.append('non_graphql_endpoint')
                query = literal(call.args[1], environment) if len(call.args) > 1 else UNKNOWN
                if not isinstance(query, str):
                    reasons.append('unresolved_query_expression')
                operation = contract['default_operation']
                if len(call.args) > 2:
                    operation = literal(call.args[2], environment)
                for keyword in call.keywords:
                    if keyword.arg == 'operation':
                        operation = literal(keyword.value, environment)
                    elif keyword.arg == 'headers':
                        if literal(keyword.value, environment) != {}:
                            reasons.append('header_dependent_context_unavailable_to_detector')
                    else:
                        reasons.append('unsupported_helper_keyword')
                if len(call.args) > 3 or not isinstance(operation, str) or operation != 'query':
                    reasons.append('unsupported_helper_argument_binding')
                label, basis = classify(function.name, assertions, query if isinstance(query, str) else '', sink_text)
                if label is None:
                    reasons.append(basis)
                base['id'] = 'dvga_v14:' + digest((path + ':' + function.name + ':' + str(call.lineno)).encode('utf8'))
                if reasons:
                    quarantined.append(dict(base, label=None, reasons=sorted(set(reasons)),
                        query_expression=ast.get_source_segment(source, call.args[1]) if len(call.args) > 1 else None,
                        helper_call=ast.get_source_segment(source, call)))
                    continue
                request = {'method': 'POST', 'url': endpoint,
                           'body': canonical({operation: query})}
                family = operation_family(query)
                candidate = dict(base, input_unit='http', **request, label=label,
                    group_id='dvga_application:' + COMMIT,
                    family_id='dvga_graphql_root:' + family, family_definition='GraphQL root field proxy; all DVGA rows share one application group regardless of root field.',
                    label_status='published_test_expectation_not_observed', label_basis=basis,
                    representation_status='source_derived_http_json_not_captured_wire',
                    wire_observed=False, serialized_body_policy=contract['serialization'],
                    rendering_policy={'source_object': 'requests.post(url,json={operation:query})',
                                      'canonical_JSON': 'ensure_ascii=False,sort_keys=True,separators=(comma,colon)',
                                      'wire_bytes_observed': False, 'body_verbatim_wire': False,
                                      'query_string_value': 'Exact resolved upstream Python string literal; no new payload values'},
                    synthesis='No new query values or labelled variations; canonical JSON serialization of resolved upstream literal only.',
                    source_query_sha256=digest(query.encode('utf8')),
                    input_sha256=digest(canonical(request).encode('utf8')),
                    source_license='MIT', source_repository='https://github.com/' + REPOSITORY)
                if label in sinks:
                    candidate['provenance'] += sinks[label]
                candidates.append(candidate)
    return candidates, quarantined


def build():
    manifest = check_sources()
    contract = helper_contract(text('tests/common.py'))
    sinks, sink_text = sink_contract(manifest)
    candidates, quarantined = [], []
    for path in TEST_FILES:
        a, b = parse_tests(text(path), path, contract, manifest, sinks, sink_text)
        candidates.extend(a)
        quarantined.extend(b)
    return candidates, quarantined, manifest, contract


def extract():
    physical(RELEASE)
    physical(AUDIT)
    candidates, quarantined, manifest, contract = build()
    for name, rows in (('dvga_candidates.jsonl', candidates), ('dvga_quarantine.jsonl', quarantined)):
        with (RELEASE / name).open('x', encoding='utf8') as stream:
            for row in rows:
                stream.write(canonical(row) + '\n')
    result = {'schema': 'dvga-v14-source-derived-candidates-1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'repository': manifest['repository'], 'commit': COMMIT, 'license': 'MIT',
              'candidates': len(candidates), 'quarantine': len(quarantined),
              'class_counts': dict(Counter(r['label'] for r in candidates)),
              'family_counts': dict(Counter(r['family_id'] for r in candidates)),
              'independent_application_groups': len({r['group_id'] for r in candidates}),
              'source_manifest_sha256': digest((SOURCE / 'SOURCE_MANIFEST.json').read_bytes()),
              'helper_contract': contract, 'all_roles_unassigned': True, 'fit_admitted': False,
              'candidate_file_sha256': digest((RELEASE / 'dvga_candidates.jsonl').read_bytes()),
              'quarantine_file_sha256': digest((RELEASE / 'dvga_quarantine.jsonl').read_bytes()),
              'source_files': {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in sorted(Path(__file__).parent.glob('*.py'))},
              'scope': 'Published test expectations + source-derived HTTP JSON. Not captured traffic, successful execution, human gold or independent multiapp validation.'}
    with (RELEASE / 'dvga_manifest.json').open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('DVGA_CANDIDATES', result['candidates'], result['class_counts'], 'quarantine', len(quarantined), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('extract', 'count'))
    args = parser.parse_args()
    if args.stage == 'extract':
        extract()
    else:
        candidates, quarantined, _, _ = build()
        print(len(candidates), dict(Counter(r['label'] for r in candidates)), 'quarantine', len(quarantined))
