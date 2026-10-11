"""Synthetic format/visibility checks; never reads real or human-labelled inputs."""
from __future__ import annotations

import collections
import io
import stat
import unittest
import zipfile

from practice.sources.production2025.audit import (
    MAX_LINE, eligibility, merge_state, new_state, parse_record, safe_members, transactions,
)
from practice.sources.production2025.prepare_local_review import screen


def record(method="GET", url="/search?q=%27+OR+1%3D1--", body=b"", messages=(), response=b""):
    sections = {
        "A": [b"[01/Aug/2025:00:00:00 +0000] opaque-id 1.2.3.4 5 1.2.3.4 80\n"],
        "B": [(f"{method} {url} HTTP/1.1\n").encode(), (f"Content-Length: {len(body)}\n").encode(), b"\n"],
        "H": [item.encode() + b"\n" for item in messages],
    }
    if body:
        sections["C"] = [body + b"\n"]
    # Responses are present only to prove the request parser ignores them.
    sections["E"], sections["F"] = [response], [b"HTTP/1.1 403 Forbidden\n"]
    return sections


def message(location="ARGS:q", tag="attack-sqli", rule="942100", data=""):
    return f'Message: Warning. detected at {location}. [file "rules.conf"] [id "{rule}"] [data "{data}"] [tag "{tag}"]'


class AuditTests(unittest.TestCase):
    def test_header_only_source_signal_is_excluded(self):
        parsed = parse_record(record(url="/catalog?q=books", messages=[message("REQUEST_HEADERS:User-Agent")]))
        self.assertEqual(eligibility(new_state(parsed, "day/log")), "evidence_only_in_omitted_fields")
        self.assertEqual(parsed["visible_categories"], [])

    def test_attacker_data_cannot_forge_match_location(self):
        parsed = parse_record(record(url="/catalog", messages=[message("REQUEST_HEADERS:User-Agent", data="payload found within ARGS:q")]))
        self.assertEqual(parsed["visible_categories"], [])

    def test_request_rules_aggregate_once_and_response_never_labels(self):
        parsed = parse_record(record(messages=[message(), message(rule="942160")], response=b"<script>attack-sqli</script>"))
        self.assertEqual(parsed["message_count"], 2)
        self.assertEqual(eligibility(new_state(parsed, "day/log")), "candidate_sqli")
        clean = parse_record(record(url="/catalog", response=b"<script>SQL injection</script>"))
        self.assertEqual(eligibility(new_state(clean, "day/log")), "other_or_untagged")

    def test_generic_rce_and_lfi_are_not_exact_class_aliases(self):
        parsed = parse_record(record(messages=[message(tag="attack-rce", rule="944100"), message(tag="attack-lfi", rule="930130")]))
        self.assertEqual(parsed["source_categories"], ["other_file_access", "other_rce"])
        self.assertEqual(eligibility(new_state(parsed, "day/log")), "other_or_untagged")

    def test_parent_path_syntax_required_for_traversal_candidate(self):
        visible = parse_record(record(url="/file?path=..%2f..%2fcanary", messages=[message("ARGS:path", "attack-lfi", "930110")]))
        self.assertEqual(eligibility(new_state(visible, "day/log")), "candidate_path_traversal")
        redacted = parse_record(record(url="/file?path=ANON_PATH", messages=[message("ARGS:path", "attack-lfi", "930110")]))
        self.assertEqual(eligibility(new_state(redacted, "day/log")), "input_or_capture_needs_audit")

    def test_visible_copy_with_different_source_categories_is_conflict(self):
        a = parse_record(record(messages=[message()]))
        b = parse_record(record(messages=[message(tag="attack-xss", rule="941120")]))
        self.assertEqual(a["request_id"], b["request_id"])
        state = merge_state(new_state(a, "day1/log"), new_state(b, "day2/log"))
        self.assertEqual(eligibility(state), "source_candidate_conflict")
        self.assertEqual(state["raw_records"], 2)

    def test_missing_body_is_not_silently_empty_eligible(self):
        parsed = parse_record(record(method="POST", body=b"q=test", messages=[message()]))
        self.assertEqual(parsed["body"], "q=test")
        broken = record(method="POST", body=b"q=test", messages=[message()])
        del broken["C"]
        parsed = parse_record(broken)
        self.assertIn("body_not_captured", parsed["flags"])
        self.assertEqual(eligibility(new_state(parsed, "day/log")), "input_or_capture_needs_audit")

    def test_actual_body_trailing_newline_is_preserved(self):
        parsed = parse_record(record(method="POST", body=b"line\n"))
        self.assertEqual(parsed["body"], "line\n")

    def test_stream_discards_response_and_bounds_lines(self):
        log = b"--abc-A--\n[time] id ip port ip port\n--abc-B--\nGET / HTTP/1.1\n\n--abc-E--\nresponse secret\n--abc-H--\nMessage: text\n--abc-Z--\n"
        diag = collections.Counter()
        parsed = list(transactions(io.BytesIO(log), diag))
        self.assertEqual(len(parsed), 1)
        self.assertNotIn("E", parsed[0])
        self.assertEqual(diag["complete_records"], 1)
        with self.assertRaises(ValueError):
            list(transactions(io.BytesIO(b"x" * (MAX_LINE + 1)), collections.Counter()))
        with self.assertRaises(ValueError):
            list(transactions(io.BytesIO(b"--abc-A--\n--def-B--\n"), collections.Counter()))

    def test_zip_names_and_symlinks_rejected_without_extraction(self):
        for name, symlink in (("../modsec_audit.anon.log", False), ("C:/modsec_audit.anon.log", False), ("day/modsec_audit.anon.log", True)):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                entry = zipfile.ZipInfo(name)
                if symlink:
                    entry.create_system = 3
                    entry.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(entry, b"inert")
            buffer.seek(0)
            with zipfile.ZipFile(buffer) as archive, self.assertRaises(ValueError):
                safe_members(archive)

    def test_local_review_screen_checks_decoded_values_without_changing_input(self):
        row = {"url": "/search?%2570assword=example", "body": ""}
        original = dict(row)
        reasons = screen(row, {"privacy_flags": [], "flags": []})
        self.assertIn("decoded_sensitive_key", reasons)
        self.assertEqual(row, original)
        row = {"url": "/search?q=hello", "body": "contact=user%2540example.invalid"}
        self.assertIn("decoded_email_like_value", screen(row, {"privacy_flags": [], "flags": []}))


if __name__ == "__main__":
    unittest.main()
