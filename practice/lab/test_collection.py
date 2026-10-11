import importlib.util
from pathlib import Path
import unittest
import urllib.request

spec = importlib.util.spec_from_file_location('lab_collect', Path(__file__).with_name('collect.py'))
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)


class CollectionGuardTests(unittest.TestCase):
    def test_arbitrary_remote_url_rejected_before_network(self):
        client = collector.Client('dvwa')
        for target in ['https://example.com/', '//example.com/', 'http://127.0.0.1/']:
            with self.assertRaises(ValueError):
                client.send('GET', target)

    def test_redirect_cannot_escape_lab_origin(self):
        guard = collector.SameOriginRedirect('http://diploma-lab-dvwa')
        request = urllib.request.Request('http://diploma-lab-dvwa/login.php')
        with self.assertRaises(ValueError):
            guard.redirect_request(request, None, 302, 'Found', {}, 'http://example.com/')
        result = guard.redirect_request(request, None, 302, 'Found', {}, 'http://diploma-lab-dvwa/index.php')
        self.assertEqual(result.full_url, 'http://diploma-lab-dvwa/index.php')

    def test_command_input_echo_is_not_stdout_evidence(self):
        marker = collector.MARKER
        self.assertFalse(collector.marker_output('ip: 127.0.0.1; echo ' + marker, 200)['pass'])
        self.assertTrue(collector.marker_output('<pre>\n' + marker + '\n</pre>', 200)['pass'])

    def test_xss_evidence_does_not_claim_browser_execution(self):
        oracle = collector.xss_reflection('<svg onload="this.dataset.x=1"></svg>')
        evidence = oracle('<h3><svg onload="this.dataset.x=1"></svg></h3>', 200)
        self.assertTrue(evidence['pass'])
        self.assertIn('not measured', evidence['note'])


if __name__ == '__main__':
    unittest.main()
