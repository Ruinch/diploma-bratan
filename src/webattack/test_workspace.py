"""Custody failures must stop release selection without touching real artifacts."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import subprocess
import sys
from unittest.mock import patch
import copy
from . import adapters

from . import workspace as ws


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('experiments/_template', 'models', 'audits/check', 'apps/research_cli/releases', 'data/releases/sample', 'src/example'):
            (self.root / name).mkdir(parents=True, exist_ok=True)
        original = Path(__file__).resolve().parents[2]
        shutil.copyfile(original / 'experiments/_template/protocol.json', self.root / 'experiments/_template/protocol.json')
        ws.create_json(self.root / 'experiments/catalog.json', {'experiments': {}})
        ws.create_json(self.root / 'models/catalog.json', {'models': {}})
        (self.root / 'data/releases/sample/manifest.json').write_text('{"role":"fit"}')
        (self.root / 'src/example/model.py').write_text('# inert test implementation\n')

    def create(self):
        return ws.experiment_create(self.root, 'score-ranking', '2026-12-04', 'Score ranking')

    def freeze(self):
        desc = self.create()
        run_id = desc['id']
        p = self.root / desc['locations']['experiment'] / 'protocol.json'
        protocol = ws.read(p)
        protocol.update({key: 'Declared before fitting' for key in ('question', 'method', 'comparison_plan', 'selection_rule', 'decision_policy')})
        protocol['data_manifests'] = [ws.binding(self.root, 'data/releases/sample/manifest.json')]
        protocol['source_files'] = [ws.binding(self.root, 'src/example/model.py')]
        ws.replace_json(p, protocol)
        ws.experiment_freeze(self.root, run_id)
        return desc

    def candidate(self):
        desc = self.freeze()
        folder = self.root / 'models/candidate'
        folder.mkdir()
        (folder / 'weights.json').write_text('{"weights":[0]}')
        record = {'schema': 'webattack.model/1', 'id': 'candidate', 'display_name': 'Candidate classifier',
                  'experiment_id': desc['id'], 'adapter': 'candidate-adapter', 'input_contract': ws.CONTRACT,
                  'class_order': ws.CLASSES, 'artifacts': [ws.binding(self.root, 'models/candidate/weights.json')]}
        ws.create_json(folder / 'model.json', record)
        ws.model_register(self.root, 'models/candidate/model.json')
        return record

    def validation(self):
        (self.root / 'audits/check/result.json').write_text('{"comparison":"passed"}')
        receipt = {'schema': 'webattack.validation/1', 'model_id': 'candidate',
                   'model_manifest_sha256': ws.digest(self.root / 'models/candidate/model.json'),
                   'passed': True, 'scope': 'offline_research',
                   'checks': {k: True for k in ('contract', 'artifact_integrity', 'behavior_comparison')},
                   'evidence': [ws.binding(self.root, 'audits/check/result.json')]}
        ws.create_json(self.root / 'audits/check/validation.json', receipt)

    def test_create_reserves_locations_without_empty_model_or_data_trees(self):
        desc = self.create()
        self.assertEqual(desc['id'], '20261204-score-ranking')
        self.assertTrue((self.root / desc['locations']['experiment'] / 'metrics').is_dir())
        self.assertFalse((self.root / desc['locations']['model']).exists())
        self.assertFalse((self.root / 'apps/research_cli/active.json').exists())

    def test_collision_refuses_to_overwrite_run(self):
        self.create()
        before = (self.root / 'experiments/catalog.json').read_bytes()
        with self.assertRaises(ValueError):
            self.create()
        self.assertEqual(before, (self.root / 'experiments/catalog.json').read_bytes())

    def test_invalid_names_dates_and_paths_rejected(self):
        for slug in ('../escape', 'Run 01', 'v_100', '/root', 'a\\b'):
            with self.assertRaises(ValueError):
                ws.experiment_create(self.root, slug, '2026-12-04', 'Invalid')
        for path in ('../outside', '/absolute', 'C:/outside', '.git/config'):
            with self.assertRaises(ValueError):
                ws.safe(self.root, path, exists=False)
        with self.assertRaises(ValueError):
            ws.experiment_create(self.root, 'valid', '2026-02-30', 'Invalid date')

    def test_known_workspace_junction_rejected(self):
        original = Path(__file__).resolve().parents[2]
        if not (original / 'models/current').exists():
            self.skipTest('Historical junction absent')
        with self.assertRaises(ValueError):
            ws.safe(original, 'models/current')

    def test_protocol_cannot_freeze_incomplete(self):
        desc = self.create()
        with self.assertRaises(ValueError):
            ws.experiment_freeze(self.root, desc['id'])
        self.assertFalse((self.root / desc['locations']['experiment'] / 'protocol.lock.json').exists())

    def test_source_tamper_detected_after_freeze(self):
        desc = self.freeze()
        self.assertTrue(ws.experiment_check(self.root, desc['id'])['lock_verified'])
        (self.root / 'src/example/model.py').write_text('# changed\n')
        with self.assertRaises(ValueError):
            ws.experiment_check(self.root, desc['id'])

    def test_protocol_tamper_detected_after_freeze(self):
        desc = self.freeze()
        p = self.root / desc['locations']['experiment'] / 'protocol.json'
        content = ws.read(p)
        content['selection_rule'] = 'Choose after looking at test'
        ws.replace_json(p, content)
        with self.assertRaises(ValueError):
            ws.experiment_check(self.root, desc['id'])

    def test_register_does_not_activate_and_rejects_duplicate(self):
        self.candidate()
        self.assertFalse((self.root / 'apps/research_cli/active.json').exists())
        with self.assertRaises(ValueError):
            ws.model_register(self.root, 'models/candidate/model.json')

    def test_unimplemented_adapter_cannot_release(self):
        self.candidate()
        self.validation()
        with self.assertRaises(ValueError):
            ws.release_create(self.root, 'research-test', 'candidate', 'audits/check/validation.json')

    def test_release_create_then_activate_and_rollback(self):
        self.candidate()
        self.validation()
        with patch.object(ws, 'adapter_available', return_value=True):
            for release_id in ('research-first', 'research-second'):
                ws.release_create(self.root, release_id, 'candidate', 'audits/check/validation.json')
            self.assertFalse((self.root / 'apps/research_cli/active.json').exists())
            ws.create_json(self.root / 'apps/research_cli/active.json', {})
            ws.release_activate(self.root, 'research-second')
            ws.release_activate(self.root, 'research-first')
            self.assertEqual(ws.release_check(self.root)[0]['id'], 'research-first')

    def test_candidate_weights_tamper_blocks_release(self):
        self.candidate()
        self.validation()
        (self.root / 'models/candidate/weights.json').write_text('{"weights":[1]}')
        with self.assertRaises(ValueError):
            ws.release_create(self.root, 'research-test', 'candidate', 'audits/check/validation.json')

    def test_validation_evidence_tamper_blocks_activation(self):
        self.candidate()
        self.validation()
        with patch.object(ws, 'adapter_available', return_value=True):
            ws.release_create(self.root, 'research-test', 'candidate', 'audits/check/validation.json')
            ws.create_json(self.root / 'apps/research_cli/active.json', {})
            (self.root / 'audits/check/result.json').write_text('{"comparison":"changed"}')
            with self.assertRaises(ValueError):
                ws.release_activate(self.root, 'research-test')
            self.assertEqual(ws.read(self.root / 'apps/research_cli/active.json'), {})

    def test_false_archived_exemption_rejected(self):
        self.candidate()
        p = self.root / 'models/candidate/model.json'
        item = ws.read(p)
        item['archived'] = True
        ws.replace_json(p, item)
        with self.assertRaises(ValueError):
            ws.model_check(self.root, 'models/candidate/model.json')

    def test_catalog_lock_rejects_concurrent_write(self):
        with ws.locked(self.root):
            with self.assertRaises(FileExistsError):
                self.create()
        self.assertEqual(ws.read(self.root / 'experiments/catalog.json')['experiments'], {})

    def test_adapter_dispatch_is_extensible_without_legacy_inference(self):
        class CandidateAdapter:
            @staticmethod
            def supports(model):
                return model['id'] == 'candidate'

            def __init__(self, root, model):
                self.model = model

            def predict(self, request, representation):
                return {'selected': self.model['id'], 'request': str(request)}
        self.candidate()
        self.validation()
        with patch.dict(adapters.ADAPTERS, {'candidate-adapter': CandidateAdapter}):
            ws.release_create(self.root, 'research-new-method', 'candidate', 'audits/check/validation.json')
            ws.create_json(self.root / 'apps/research_cli/active.json', {})
            ws.release_activate(self.root, 'research-new-method')
            _, model = ws.release_check(self.root)
            self.assertEqual(adapters.get(self.root, model).predict('inert.json', 'primary')['selected'], 'candidate')

    def test_prediction_contract_rejects_wrong_classes_nan_and_execution(self):
        value = {'request_executed': False, 'training_started': False, 'representations': {'primary': {
            'heads': {'map': {'raw': {'class': 'normal', 'probabilities': {k: .2 for k in ws.CLASSES}}}}}}}
        adapters.validate_prediction(value, ws.CLASSES)
        for failure in ('nan', 'classes', 'executed'):
            changed = copy.deepcopy(value)
            probabilities = changed['representations']['primary']['heads']['map']['raw']['probabilities']
            if failure == 'nan':
                probabilities['normal'] = float('nan')
            elif failure == 'classes':
                probabilities['unknown'] = probabilities.pop('sqli')
            else:
                changed['request_executed'] = True
            with self.assertRaises(ValueError):
                adapters.validate_prediction(changed, ws.CLASSES)

    def test_request_contract_rejects_extra_fields(self):
        p = self.root / 'request.json'
        p.write_text('{"method":"GET","url":"/health","body":"","label":"normal"}')
        with self.assertRaises(ValueError):
            adapters.validate_request(p)

    def test_cli_creates_only_in_isolated_workspace_and_refuses_unfinished_freeze(self):
        original = Path(__file__).resolve().parents[2]
        for name in ('tools/manage.py', 'src/webattack/__init__.py', 'src/webattack/workspace.py', 'src/webattack/adapters.py'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / name, target)
        command = [sys.executable, '-B', str(self.root / 'tools/manage.py')]
        created = subprocess.run(command + ['experiment', 'create', 'cli-roundtrip', '--date', '2026-12-04', '--title', 'CLI fixture'],
                                 cwd=self.root, capture_output=True, text=True)
        self.assertEqual(created.returncode, 0, created.stderr)
        run_id = json.loads(created.stdout)['id']
        refused = subprocess.run(command + ['experiment', 'freeze', run_id], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(refused.returncode, 1)
        self.assertIn('Complete protocol field', refused.stderr)
        self.assertFalse((self.root / 'apps/research_cli/active.json').exists())


if __name__ == '__main__':
    unittest.main()
