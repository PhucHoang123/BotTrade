import tempfile
import unittest
from pathlib import Path

from research_log import (
    ResearchLogError,
    append_event,
    canonical_json,
    compute_record_hash,
    load_events,
    verify_log,
)


class ResearchLogTests(unittest.TestCase):
    def registration(self, experiment_id="C01"):
        return {
            "experiment_id": experiment_id,
            "event_type": "REGISTERED",
            "timestamp": "2026-10-17T12:00:00Z",
            "spec_path": "research/specs/C01.json",
            "spec_sha256": "a" * 64,
        }

    def test_append_load_and_verify_hash_chain(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "research" / "experiment_log.jsonl"
            first = append_event(path, self.registration())
            second = append_event(
                path,
                {
                    "experiment_id": "C01",
                    "event_type": "COMPLETED",
                    "timestamp": "2026-10-17T13:00:00Z",
                    "result_path": "outputs/c01/results.json",
                },
            )

            self.assertEqual(first["sequence"], 1)
            self.assertIsNone(first["previous_hash"])
            self.assertEqual(first["record_hash"], compute_record_hash(first))
            self.assertEqual(second["sequence"], 2)
            self.assertEqual(second["previous_hash"], first["record_hash"])
            self.assertEqual(second["record_hash"], compute_record_hash(second))
            self.assertEqual(verify_log(path), [first, second])
            self.assertEqual(load_events(path), [first, second])

            raw_lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(raw_lines, [canonical_json(first), canonical_json(second)])

    def test_tampered_event_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            append_event(path, self.registration())
            original = path.read_text(encoding="utf-8")
            path.write_text(
                original.replace("research/specs/C01.json", "research/specs/C99.json"),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ResearchLogError, "record_hash mismatch"):
                verify_log(path)

    def test_duplicate_registration_is_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            append_event(path, self.registration())
            before = path.read_bytes()

            with self.assertRaisesRegex(ResearchLogError, "Duplicate REGISTERED"):
                append_event(path, self.registration())

            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(verify_log(path)), 1)

    def test_second_terminal_event_is_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            append_event(path, self.registration())
            append_event(
                path,
                {
                    "experiment_id": "C01",
                    "event_type": "FAILED",
                    "timestamp": "2026-10-17T13:00:00Z",
                    "reason": "data failure",
                },
            )
            before = path.read_bytes()

            with self.assertRaisesRegex(ResearchLogError, "Duplicate terminal"):
                append_event(
                    path,
                    {
                        "experiment_id": "C01",
                        "event_type": "COMPLETED",
                        "timestamp": "2026-10-17T14:00:00Z",
                    },
                )

            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(len(verify_log(path)), 2)

    def test_malformed_json_and_broken_chain_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            malformed = Path(tmp) / "malformed.jsonl"
            malformed.write_text('{"event_type":\n', encoding="utf-8")
            with self.assertRaisesRegex(ResearchLogError, "Malformed JSON at line 1"):
                verify_log(malformed)

            chain = Path(tmp) / "chain.jsonl"
            append_event(chain, self.registration())
            append_event(
                chain,
                {
                    "experiment_id": "C01",
                    "event_type": "COMPLETED",
                    "timestamp": "2026-10-17T13:00:00Z",
                },
            )
            records = load_events(chain)
            records[1]["previous_hash"] = "0" * 64
            records[1]["record_hash"] = compute_record_hash(records[1])
            chain.write_text(
                "".join(canonical_json(record) + "\n" for record in records),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ResearchLogError, "previous_hash mismatch"):
                verify_log(chain)

    def test_registration_requires_spec_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            missing_hash = self.registration()
            del missing_hash["spec_sha256"]
            with self.assertRaisesRegex(ResearchLogError, "spec_sha256"):
                append_event(path, missing_hash)
            self.assertFalse(path.exists())

    def test_terminal_event_requires_prior_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            with self.assertRaisesRegex(ResearchLogError, "unregistered experiment"):
                append_event(
                    path,
                    {
                        "experiment_id": "C01",
                        "event_type": "FAILED",
                        "timestamp": "2026-10-17T13:00:00Z",
                    },
                )
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
