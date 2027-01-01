from __future__ import annotations

import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import discord_reporter as reporter


GOOD_WEBHOOK = "https://discord.com/api/webhooks/123456789/secret-token-value"


def csv_record(*values: str) -> bytes:
    stream = StringIO(newline="")
    csv.writer(stream, lineterminator="\r\n").writerow(values)
    return stream.getvalue().encode("utf-8")


def write_log(path: Path, rows: list[tuple[str, str, str, str]]) -> None:
    with path.open("wb") as handle:
        handle.write(csv_record(*reporter.EVENT_HEADER))
        for row in rows:
            handle.write(csv_record(*row))


class RecordingClient:
    def __init__(self, fail: bool = False) -> None:
        self.messages: list[str] = []
        self.fail = fail

    def send(self, content: str) -> None:
        if self.fail:
            raise reporter.DeliveryError("simulated delivery failure")
        self.messages.append(content)


class FakeResponse:
    status = 200

    def getcode(self) -> int:
        return self.status

    def read(self, limit: int = -1) -> bytes:
        return b'{"id":"987654321"}'

    def close(self) -> None:
        pass


class BodyResponse(FakeResponse):
    def __init__(self, body: bytes, *, final_url: str | None = None) -> None:
        self.body = body
        self.final_url = final_url

    def read(self, limit: int = -1) -> bytes:
        return self.body if limit < 0 else self.body[:limit]

    def geturl(self) -> str:
        return self.final_url or GOOD_WEBHOOK + "?wait=true"


class Cp1252Stream:
    encoding = "cp1252"

    def __init__(self) -> None:
        self.value = ""

    def write(self, value: str) -> int:
        value.encode(self.encoding)
        self.value += value
        return len(value)

    def flush(self) -> None:
        pass


class DiscordReporterTests(unittest.TestCase):
    def test_parser_defaults_to_dry_run_and_tail_from_end(self) -> None:
        args = reporter.build_parser().parse_args(["tail", "--once"])
        self.assertFalse(args.send)
        self.assertFalse(args.from_start)

    def test_webhook_is_loaded_only_from_environment_and_validated(self) -> None:
        with self.assertRaisesRegex(reporter.ReporterError, reporter.WEBHOOK_ENV):
            reporter.webhook_from_environment({})
        self.assertEqual(
            reporter.webhook_from_environment({reporter.WEBHOOK_ENV: GOOD_WEBHOOK}),
            GOOD_WEBHOOK,
        )
        for bad in (
            "http://discord.com/api/webhooks/123/token",
            "https://example.com/api/webhooks/123/token",
            "https://discord.com.evil.example/api/webhooks/123/token-value",
            "https://user@discord.com/api/webhooks/123/token-value",
            "https://discord.com/not-a-webhook/123/token",
            "https://discord.com:444/api/webhooks/123/token",
            "https://discord.com/api/webhooks/123/token?wait=true",
            "https://discord.com/api/webhooks/123/%2Ftoken-value",
            " https://discord.com/api/webhooks/123/token-value",
            "https://discord.com/api/webhooks/123/token-value\n",
        ):
            with self.assertRaises(reporter.ReporterError):
                reporter.webhook_from_environment({reporter.WEBHOOK_ENV: bad})

    def test_redaction_removes_webhook_and_secret_assignments(self) -> None:
        value = f"failed {GOOD_WEBHOOK} token=abc123 api_key:xyz password=hunter2"
        cleaned = reporter.redact_text(value)
        self.assertNotIn("secret-token-value", cleaned)
        self.assertNotIn("abc123", cleaned)
        self.assertNotIn("xyz", cleaned)
        self.assertNotIn("hunter2", cleaned)
        self.assertIn("[REDACTED_WEBHOOK]", cleaned)

    def test_redaction_removes_bearer_authorization_value(self) -> None:
        cleaned = reporter.redact_text("Authorization: Bearer private-access-token")
        self.assertNotIn("private-access-token", cleaned)
        self.assertIn("[REDACTED]", cleaned)

    def test_explicit_443_webhook_is_accepted_and_fully_redacted(self) -> None:
        url = "https://discord.com:443/api/webhooks/123456789/secret-token-value"
        self.assertEqual(reporter.webhook_from_environment({reporter.WEBHOOK_ENV: url}), url)
        cleaned = reporter.redact_text("delivery failed for " + url)
        self.assertNotIn("secret-token-value", cleaned)
        self.assertIn("[REDACTED_WEBHOOK]", cleaned)

    def test_cli_rejects_malformed_webhook_without_echoing_credential(self) -> None:
        secret = "private-malformed-token"
        malformed = f" https://discord.com/api/webhooks/123456789/{secret}"
        errors = StringIO()
        with patch.dict(os.environ, {reporter.WEBHOOK_ENV: malformed}, clear=False), patch.object(
            reporter.sys, "stderr", errors
        ):
            self.assertEqual(reporter.main(["test", "--send"]), 2)
        self.assertNotIn(secret, errors.getvalue())

    def test_discord_payload_disables_mentions_and_forces_wait(self) -> None:
        captured: dict[str, object] = {}

        def opener(request, *, timeout):
            captured["url"] = request.full_url
            captured["payload"] = json.loads(request.data.decode("utf-8"))
            captured["timeout"] = timeout
            return FakeResponse()

        client = reporter.DiscordClient(GOOD_WEBHOOK, opener=opener)
        client.send("hello @everyone")
        self.assertEqual(captured["url"], GOOD_WEBHOOK + "?wait=true")
        self.assertEqual(captured["payload"]["allowed_mentions"], {"parse": []})
        self.assertEqual(captured["payload"]["embeds"][0]["description"], "hello @everyone")
        self.assertEqual(captured["payload"]["embeds"][0]["title"], "BotTrade | Paper")

    def test_429_retry_is_bounded_and_honors_retry_after(self) -> None:
        calls = 0
        sleeps: list[float] = []

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPError(
                    request.full_url,
                    429,
                    "limited",
                    {"Retry-After": "0.25"},
                    BytesIO(b'{"retry_after": 0.5}'),
                )
            return FakeResponse()

        client = reporter.DiscordClient(GOOD_WEBHOOK, opener=opener, sleeper=sleeps.append)
        client.send("test")
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [0.5])

    def test_long_server_rate_limit_is_honored_beyond_exponential_backoff(self) -> None:
        calls = 0
        sleeps: list[float] = []

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPError(
                    request.full_url,
                    429,
                    "limited",
                    {"Retry-After": "65"},
                    BytesIO(b'{"retry_after": 65}'),
                )
            return FakeResponse()

        client = reporter.DiscordClient(
            GOOD_WEBHOOK,
            opener=opener,
            sleeper=sleeps.append,
            max_backoff=10,
            max_retry_window=70,
        )
        client.send("test")
        self.assertEqual(calls, 2)
        self.assertEqual(sleeps, [65])

    def test_rate_limit_cannot_exceed_total_retry_window(self) -> None:
        sleeps: list[float] = []

        def opener(request, *, timeout):
            raise HTTPError(
                request.full_url,
                429,
                "limited",
                {"Retry-After": "65"},
                BytesIO(b'{"retry_after": 65}'),
            )

        client = reporter.DiscordClient(
            GOOD_WEBHOOK,
            opener=opener,
            sleeper=sleeps.append,
            max_retry_window=60,
        )
        with self.assertRaisesRegex(reporter.DeliveryError, "total retry window"):
            client.send("test")
        self.assertEqual(sleeps, [])

    def test_permanent_http_error_is_not_retried_or_leaked(self) -> None:
        calls = 0

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            raise HTTPError(request.full_url, 403, "forbidden", {}, BytesIO(b"secret body"))

        client = reporter.DiscordClient(GOOD_WEBHOOK, opener=opener)
        with self.assertRaisesRegex(reporter.DeliveryError, "HTTP 403") as caught:
            client.send("test")
        self.assertEqual(calls, 1)
        self.assertNotIn("secret-token-value", str(caught.exception))

    def test_authentication_and_missing_webhook_errors_are_never_retried(self) -> None:
        for status in (401, 403, 404):
            with self.subTest(status=status):
                calls = 0

                def opener(request, *, timeout):
                    nonlocal calls
                    calls += 1
                    raise HTTPError(request.full_url, status, "no", {}, BytesIO(b"private response"))

                client = reporter.DiscordClient(GOOD_WEBHOOK, opener=opener, sleeper=self.fail)
                with self.assertRaisesRegex(reporter.DeliveryError, f"HTTP {status}"):
                    client.send("test")
                self.assertEqual(calls, 1)

    def test_redirect_and_invalid_acknowledgement_are_rejected(self) -> None:
        redirected = reporter.DiscordClient(
            GOOD_WEBHOOK,
            opener=lambda request, timeout: BodyResponse(
                b'{"id":"987654321"}', final_url="https://example.com/stolen"
            ),
        )
        with self.assertRaisesRegex(reporter.DeliveryError, "redirected"):
            redirected.send("test")

        for body in (b'{"id":true}', b'{"id":"not-a-snowflake"}', b"{}", b"not-json"):
            with self.subTest(body=body):
                client = reporter.DiscordClient(
                    GOOD_WEBHOOK,
                    opener=lambda request, timeout, response=body: BodyResponse(response),
                )
                with self.assertRaisesRegex(reporter.DeliveryError, "invalid delivery acknowledgement"):
                    client.send("test")

    def test_transient_retry_stops_at_configured_attempts(self) -> None:
        calls = 0
        sleeps: list[float] = []

        def opener(request, *, timeout):
            nonlocal calls
            calls += 1
            raise HTTPError(request.full_url, 503, "down", {}, BytesIO(b""))

        client = reporter.DiscordClient(
            GOOD_WEBHOOK,
            opener=opener,
            sleeper=sleeps.append,
            max_attempts=3,
            max_backoff=2,
        )
        with self.assertRaises(reporter.DeliveryError):
            client.send("test")
        self.assertEqual(calls, 3)
        self.assertEqual(sleeps, [1, 2])

    def test_csv_tailer_waits_for_complete_quoted_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            checkpoint_path = root / "cursor.json"
            write_log(events, [])
            event_log = reporter.EventLog(events, checkpoint_path)
            checkpoint = event_log.load_checkpoint(from_start=True)
            record = csv_record("2026-10-22T12:00:00Z", "LOCKED", "", "line one,\nline two")
            with events.open("ab") as handle:
                handle.write(record[:-2])
            self.assertEqual(event_log.read(checkpoint), [])
            self.assertEqual(checkpoint.offset, len(csv_record(*reporter.EVENT_HEADER)))
            with events.open("ab") as handle:
                handle.write(record[-2:])
            rows = event_log.read(checkpoint)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].row.detail, "line one,\nline two")

    def test_default_first_run_starts_at_eof_then_reads_new_row(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            write_log(events, [("2026-10-22T12:00:00Z", "LOCKED", "", "old")])
            event_log = reporter.EventLog(events, root / "cursor.json")
            checkpoint = event_log.load_checkpoint(from_start=False)
            self.assertEqual(event_log.read(checkpoint), [])
            with events.open("ab") as handle:
                handle.write(csv_record("2026-10-22T12:01:00Z", "CONNECTION_READY", "", "source=status"))
            rows = event_log.read(checkpoint)
            self.assertEqual([record.row.event for record in rows], ["CONNECTION_READY"])

    def test_checkpoint_prevents_resend_after_restart(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor)
            checkpoint = event_log.load_checkpoint(from_start=True)
            first = RecordingClient()
            self.assertEqual(reporter.process_available(event_log, checkpoint, first), 1)
            self.assertEqual(len(first.messages), 1)
            restored = event_log.load_checkpoint(from_start=True)
            second = RecordingClient()
            self.assertEqual(reporter.process_available(event_log, restored, second), 0)
            self.assertEqual(second.messages, [])

    def test_failed_delivery_does_not_advance_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor)
            checkpoint = event_log.load_checkpoint(from_start=True)
            with self.assertRaises(reporter.DeliveryError):
                reporter.process_available(event_log, checkpoint, RecordingClient(fail=True))
            self.assertFalse(cursor.exists())
            self.assertEqual(checkpoint.offset, 0)

    def test_failed_delivery_persists_outbox_and_restart_retries_same_event_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            outbox = root / "outbox.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor, outbox)
            checkpoint = event_log.load_checkpoint(from_start=True)

            with self.assertRaises(reporter.DeliveryError):
                reporter.process_available(event_log, checkpoint, RecordingClient(fail=True))
            self.assertTrue(outbox.is_file())
            pending = json.loads(outbox.read_text(encoding="utf-8"))
            self.assertRegex(pending["message_id"], r"^[0-9a-f]{64}$")
            self.assertRegex(pending["event_ids"][0], r"^[0-9a-f]{64}$")

            restored = event_log.load_checkpoint(from_start=True)
            recovered = RecordingClient()
            self.assertEqual(reporter.process_available(event_log, restored, recovered), 0)
            self.assertEqual(recovered.messages, [pending["content"]])
            self.assertFalse(outbox.exists())

            final = event_log.load_checkpoint(from_start=True)
            duplicate_check = RecordingClient()
            self.assertEqual(reporter.process_available(event_log, final, duplicate_check), 0)
            self.assertEqual(duplicate_check.messages, [])

    def test_crash_after_ack_replays_same_durable_message_without_changing_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            outbox = root / "outbox.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor, outbox)
            checkpoint = event_log.load_checkpoint(from_start=True)
            first = RecordingClient()

            with patch.object(
                event_log,
                "finalize_outbox",
                side_effect=reporter.ReporterError("simulated crash before durable acknowledgement"),
            ):
                with self.assertRaises(reporter.ReporterError):
                    reporter.process_available(event_log, checkpoint, first)
            self.assertEqual(len(first.messages), 1)
            self.assertTrue(outbox.exists())

            restored = event_log.load_checkpoint(from_start=True)
            second = RecordingClient()
            reporter.process_available(event_log, restored, second)
            self.assertEqual(second.messages, first.messages)

    def test_checkpoint_saved_before_outbox_removal_does_not_resend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            outbox = root / "outbox.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor, outbox)
            checkpoint = event_log.load_checkpoint(from_start=True)
            delivered = RecordingClient()

            with patch.object(
                event_log,
                "remove_outbox",
                side_effect=reporter.ReporterError("simulated crash after checkpoint"),
            ):
                with self.assertRaises(reporter.ReporterError):
                    reporter.process_available(event_log, checkpoint, delivered)
            self.assertEqual(len(delivered.messages), 1)
            self.assertTrue(outbox.exists())

            restored = event_log.load_checkpoint(from_start=True)
            recovered = RecordingClient()
            self.assertEqual(reporter.process_available(event_log, restored, recovered), 0)
            self.assertEqual(recovered.messages, [])
            self.assertFalse(outbox.exists())

    def test_truncated_log_resets_and_recent_hash_suppresses_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            row = ("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")
            write_log(events, [row, ("2026-10-22T12:01:00Z", "START", "", "mode=shadow")])
            event_log = reporter.EventLog(events, cursor)
            checkpoint = event_log.load_checkpoint(from_start=True)
            first = RecordingClient()
            reporter.process_available(event_log, checkpoint, first)
            write_log(events, [row])
            second = RecordingClient()
            reporter.process_available(event_log, checkpoint, second)
            self.assertEqual(second.messages, [])

    def test_same_file_rewrite_at_equal_or_larger_size_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            cursor = root / "cursor.json"
            write_log(events, [("2026-10-22T12:00:00Z", "CONNECTION_READY", "", "source=status")])
            event_log = reporter.EventLog(events, cursor)
            checkpoint = event_log.load_checkpoint(from_start=True)
            reporter.process_available(event_log, checkpoint, RecordingClient())
            old_offset = checkpoint.offset

            write_log(
                events,
                [("2026-10-22T12:01:00Z", "START", "", "mode=shadow;instrument=MNQ DEC26;extra=" + "x" * 200)],
            )
            self.assertGreaterEqual(events.stat().st_size, old_offset)
            rows = event_log.read(checkpoint)
            self.assertEqual([record.row.event for record in rows], ["START"])

    def test_invalid_header_and_malformed_record_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            events.write_text("bad,header\n", encoding="utf-8")
            with self.assertRaises(reporter.ReporterError):
                reporter.EventLog(events, root / "cursor.json").load_checkpoint(from_start=True)
            events.write_bytes(csv_record(*reporter.EVENT_HEADER) + b"a,b,c\n")
            log = reporter.EventLog(events, root / "cursor.json")
            checkpoint = log.load_checkpoint(from_start=True)
            with self.assertRaisesRegex(reporter.ReporterError, "four-column"):
                log.read(checkpoint)

    def test_embedded_header_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            events.write_bytes(
                csv_record(*reporter.EVENT_HEADER)
                + csv_record("2026-10-22T12:00:00Z", "START", "", "mode=shadow")
                + csv_record(*reporter.EVENT_HEADER)
            )
            log = reporter.EventLog(events, root / "cursor.json")
            checkpoint = log.load_checkpoint(from_start=True)
            with self.assertRaisesRegex(reporter.ReporterError, "embedded header"):
                log.read(checkpoint)

    def test_one_shot_status_requires_exact_header_and_rejects_embedded_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            events.write_bytes(csv_record("utc_time", "event", "signal", "wrong"))
            with self.assertRaisesRegex(reporter.ReporterError, "header"):
                reporter.read_all_events(events)

            events.write_bytes(
                csv_record(*reporter.EVENT_HEADER)
                + csv_record("2026-10-22T12:00:00Z", "START", "", "mode=shadow;instrument=MNQ DEC26")
                + csv_record(*reporter.EVENT_HEADER)
            )
            with self.assertRaisesRegex(reporter.ReporterError, "embedded header"):
                reporter.read_all_events(events)

    def test_status_uses_latest_start_and_ready_state(self) -> None:
        rows = [
            reporter.EventRow(
                "2026-10-22T12:00:00Z",
                "START",
                "",
                "mode=shadow;account=Sim101;entry_window=ny_middle;instrument=MNQ DEC26",
            ),
            reporter.EventRow("2026-10-22T12:00:01Z", "CONNECTION_READY", "", "source=status"),
            reporter.EventRow(
                "2026-10-22T12:30:00Z",
                "LEDGER_CLOSE",
                "",
                "shadow:target;net=24;cash=25024;floor=24000;terminal=unfinished",
            ),
        ]
        status = reporter.build_status(rows)
        self.assertIn("LAST STATUS", status)
        self.assertIn("Ready", status)
        self.assertIn("NY", status)
        self.assertIn("Shadow", status)
        self.assertIn("$25,024.00", status)
        self.assertIn("no heartbeat", status)
        self.assertRegex(status, r"<t:\d+:f>")

    def test_new_start_clears_stale_ledger_and_rollover_restores_current_snapshot(self) -> None:
        rows = [
            reporter.EventRow(
                "2026-10-22T11:00:00Z",
                "LEDGER_CLOSE",
                "",
                "shadow:target;net=24;cash=25024;floor=24000;terminal=unfinished",
            ),
            reporter.EventRow("2026-10-22T12:00:00Z", "START", "", "mode=shadow;instrument=MNQ DEC26"),
            reporter.EventRow("2026-10-22T12:00:01Z", "CONNECTION_READY", "", "source=status"),
        ]
        restarted = reporter.build_status(rows)
        self.assertNotIn("25,024", restarted)
        self.assertNotIn("state unfinished", restarted)

        rows.append(
            reporter.EventRow("2026-10-22T13:00:00Z", "SESSION_ROLLOVER", "", "cash=25010;floor=24010")
        )
        current = reporter.build_status(rows)
        self.assertIn("$25,010.00", current)
        self.assertIn("$24,010.00", current)

    def test_formatter_labels_modes_and_suppresses_zero_quantity_decisions(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        shadow = reporter.format_event(reporter.EventRow(stamp, "SHADOW_ENTRY", "abc", "2@25000.00"))
        paper = reporter.format_event(reporter.EventRow(stamp, "ENTRY_FILL", "abc", "2@25000.00"))
        skipped = reporter.format_event(
            reporter.EventRow(stamp, "DECISION", "abc", "TREND;decision=risk;qty=0;cash=25000;floor=24000")
        )
        self.assertIn("SHADOW ENTRY", shadow)
        self.assertIn("ENTRY", paper)
        self.assertIsNone(skipped)

    def test_formatter_uses_strict_account_window_labels_and_local_discord_time(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        formatted = reporter.format_event(
            reporter.EventRow(
                stamp,
                "START",
                "",
                "mode=paper;account=SimAllDay;entry_window=all_day;instrument=MNQ DEC26",
            )
        )
        self.assertIn("All-day | **STARTED**", formatted)
        self.assertIn("Paper orders", formatted)

        blocked_account = reporter.format_event(
            reporter.EventRow(
                stamp,
                "START",
                "",
                "mode=paper;account=PRIVATE_ACCOUNT;entry_window=private_window;instrument=MNQ DEC26",
            )
        )
        self.assertNotIn("PRIVATE_ACCOUNT", blocked_account)
        self.assertNotIn("private_window", blocked_account)

    def test_trade_complete_has_unambiguous_signed_result_and_campaign_label(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        positive = reporter.format_event(
            reporter.EventRow(
                stamp,
                "LEDGER_CLOSE",
                "",
                "paper:target;net=38;cash=25038;floor=24000;terminal=passed",
            )
        )
        negative = reporter.format_event(
            reporter.EventRow(
                stamp,
                "LEDGER_CLOSE",
                "",
                "paper:stop;net=-22;cash=24978;floor=24000;terminal=unfinished",
            )
        )
        flat = reporter.format_event(
            reporter.EventRow(
                stamp,
                "LEDGER_CLOSE",
                "",
                "paper:time;net=0;cash=25000;floor=24000;terminal=protected_halt",
            )
        )
        self.assertIn("P/L: +$38.00", positive)
        self.assertIn("Passed", positive)
        self.assertIn("P/L: -$22.00", negative)
        self.assertNotIn("Running", negative)
        self.assertIn("P/L: $0.00", flat)
        self.assertIn("Safety halt", flat)

    def test_formatter_never_forwards_arbitrary_detail_or_unknown_events(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        sentinel = "PRIVATE_SENTINEL_42"
        rows = [
            reporter.EventRow(stamp, "START", "", f"mode=shadow;instrument=MNQ DEC26;secret={sentinel}"),
            reporter.EventRow(stamp, "LOCKED", "", sentinel),
            reporter.EventRow(stamp, "ORDER_REJECTED", "PFM_20261022_0930_TL", sentinel),
            reporter.EventRow(stamp, "DATA_SESSION_BLOCKED", "", f"stale_bar;private={sentinel}"),
            reporter.EventRow(
                stamp,
                "DECISION",
                "PFM_20261022_0930_TL",
                f"TREND;decision=full;qty=2;cash=25000;floor=24000;planned_loss=50;private={sentinel}",
            ),
            reporter.EventRow(stamp, "SHADOW_ENTRY", "PFM_20261022_0930_TL", f"2@25000.00;{sentinel}"),
            reporter.EventRow(
                stamp,
                "SHADOW_EXIT",
                "PFM_20261022_0930_TL",
                f"target;2@25010.00;net=38;private={sentinel}",
            ),
            reporter.EventRow(
                stamp,
                "LEDGER_CLOSE",
                "",
                f"shadow:target;net=38;cash=25038;floor=24000;terminal=unfinished;private={sentinel}",
            ),
            reporter.EventRow(stamp, "PROTECTION_SUBMITTED", "PFM_20261022_0930_TL", f"qty=2;stop=24990;private={sentinel}"),
            reporter.EventRow(stamp, "ENTRY_CANCELLED_FLAT", "PFM_20261022_0930_TL", sentinel),
        ]
        messages = [reporter.format_event(row) for row in rows]
        self.assertTrue(all(sentinel not in message for message in messages if message is not None))
        self.assertIsNone(reporter.format_event(reporter.EventRow(stamp, "UNRECOGNIZED", "", sentinel)))

    def test_formatted_event_is_bounded_even_with_adversarial_numeric_field(self) -> None:
        row = reporter.EventRow(
            "2026-10-22T12:00:00Z",
            "LEDGER_CLOSE",
            "PFM_20261022_0930_TL",
            "paper:target;net=12;cash=" + "9" * 5000 + ";floor=24000;terminal=unfinished",
        )
        message = reporter.format_event(row)
        self.assertIsNotNone(message)
        self.assertLessEqual(len(message.encode("utf-8")), reporter.MAX_DISCORD_CONTENT)

    def test_multiple_cards_are_separated_and_keep_one_event_id_each(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            write_log(
                events,
                [
                    (
                        "2026-10-22T12:00:00Z",
                        "START",
                        "",
                        "mode=paper;account=Sim101;entry_window=ny_middle;instrument=MNQ DEC26",
                    ),
                    ("2026-10-22T12:00:01Z", "CONNECTION_READY", "", "source=status"),
                ],
            )
            cursor = root / "cursor.json"
            event_log = reporter.EventLog(events, cursor, root / "outbox.json")
            checkpoint = event_log.load_checkpoint(from_start=True)
            client = RecordingClient()

            self.assertEqual(reporter.process_available(event_log, checkpoint, client), 2)
            self.assertEqual(len(client.messages), 1)
            content = client.messages[0]
            self.assertIn("\n\n", content)
            self.assertNotIn("· Event `", content)
            self.assertIn("NY | **STARTED**", content)
            self.assertIn("NY | **CONNECTION**", content)
            self.assertLessEqual(len(content.encode("utf-8")), reporter.MAX_DISCORD_CONTENT)

    def test_compact_messages_identify_each_account_and_keep_critical_alerts(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        for file_name, label in (("events.csv", "NY"), ("SimAllDay.events.csv", "All-day")):
            bot = reporter._bot_label(Path(file_name))
            self.assertEqual(bot, label)
            entry = reporter.format_event(reporter.EventRow(stamp, "ENTRY_FILL", "id", "2@25000.00"), bot)
            close = reporter.format_event(reporter.EventRow(stamp, "LEDGER_CLOSE", "", "paper:id;net=-5;cash=24995;terminal=unfinished"), bot)
            alert = reporter.format_event(reporter.EventRow(stamp, "ORDER_REJECTED", "id", "private detail"), bot)
            self.assertIn(label, entry)
            self.assertIn("2 MNQ @ 25,000.00", entry)
            self.assertIn(label, close)
            self.assertIn("-$5.00", close)
            self.assertIn(label, alert)
            self.assertIn("Order rejected", alert)
            self.assertIsNone(reporter.format_event(reporter.EventRow(stamp, "DECISION", "id", "TREND;qty=2"), bot))
            self.assertIsNone(reporter.format_event(reporter.EventRow(stamp, "PROTECTION_SUBMITTED", "id", "qty=2;stop=25000"), bot))

    def test_entry_direction_comes_only_from_valid_adapter_signal(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        for suffix, direction in (("TL", "Long"), ("TS", "Short"), ("CL", "Long"), ("CS", "Short")):
            row = reporter.EventRow(stamp, "ENTRY_FILL", f"PFM_20261022_0930_{suffix}", "2@25000")
            self.assertIn(f"{direction} 2 MNQ", reporter.format_event(row, "NY"))
        malformed = reporter.EventRow(stamp, "ENTRY_FILL", "private_TS", "2@25000")
        formatted = reporter.format_event(malformed, "NY")
        self.assertNotIn("Short", formatted)
        self.assertNotIn("private_TS", formatted)

    def test_embed_has_separate_titles_and_alert_color(self) -> None:
        stamp = "2026-10-22T12:00:00Z"
        for bot, account in (("NY", "Sim101"), ("All-day", "SimAllDay")):
            entry = reporter.format_event(reporter.EventRow(stamp, "ENTRY_FILL", "PFM_20261022_0930_TL", "2@25000"), bot)
            closed = reporter.format_event(reporter.EventRow(stamp, "LEDGER_CLOSE", "", "paper:id;net=38;cash=25038;terminal=unfinished"), bot)
            embed = reporter._notification_embed(entry + "\n\n" + closed)
            self.assertIn(account, embed["title"])
            self.assertIn("Long 2 MNQ", embed["description"])
            self.assertIn("P/L: +$38.00", embed["description"])
            self.assertNotIn(bot + " |", embed["description"])
            alert = reporter._notification_embed(reporter.format_event(reporter.EventRow(stamp, "LOCKED", "", ""), bot))
            self.assertEqual(alert["color"], 0xA64B45)
            self.assertIn("new entries blocked", alert["description"])
        old_outbox = reporter._notification_embed("old pending notification")
        self.assertEqual(old_outbox["description"], "old pending notification")

    def test_new_ny125_account_has_isolated_title_and_calendar_alerts(self) -> None:
        stamp = "2026-11-02T14:30:00Z"
        bot = reporter._bot_label(Path("SimNY125.events.csv"))
        self.assertEqual(bot, "NY 1.25R")
        entry = reporter.format_event(reporter.EventRow(stamp, "ENTRY_FILL", "PFN_20261102_0930_TS", "2@25000"), bot)
        self.assertIn("Short 2 MNQ", entry)
        self.assertEqual(reporter._notification_embed(entry)["title"], "NY 1.25R Research | SimNY125")
        alert = reporter.format_event(reporter.EventRow(stamp, "NEWS_BLOCKED", "", "calendar_stale"), bot)
        self.assertIn("entries blocked", alert)
        self.assertEqual(reporter._notification_embed(alert)["color"], 0xA64B45)
        self.assertIsNone(reporter.format_event(reporter.EventRow(stamp, "NEWS_BLOCKED", "", "news_window"), bot))
        self.assertIn("PROFIT STOP", reporter.format_event(reporter.EventRow(stamp, "PROFIT_STOP", "", ""), bot))

    def test_default_checkpoint_is_local_and_mode_separated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            local = root / "local"
            with patch.dict(os.environ, {"LOCALAPPDATA": str(local)}):
                dry = reporter.default_checkpoint(events, send=False)
                send = reporter.default_checkpoint(events, send=True)
            self.assertTrue(dry.is_relative_to(local))
            self.assertTrue(send.is_relative_to(local))
            self.assertNotEqual(dry, send)
            self.assertNotEqual(dry.parent, events.parent)

    def test_credential_is_dpapi_wrapped_outside_repo_and_environment_overrides_store(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory) / "local-app-data"
            credential_path = reporter.default_credential_path({"LOCALAPPDATA": str(local)})
            store = reporter.CredentialStore(credential_path)
            with (
                patch.object(reporter, "_dpapi_protect", return_value=b"opaque-user-bound-ciphertext"),
                patch.object(reporter, "_mark_hidden"),
            ):
                store.save(GOOD_WEBHOOK)
            raw = credential_path.read_bytes()
            self.assertTrue(credential_path.is_relative_to(local))
            self.assertNotIn(GOOD_WEBHOOK.encode("utf-8"), raw)
            self.assertTrue(raw.startswith(reporter._CREDENTIAL_MAGIC))

            with patch.object(reporter, "_dpapi_unprotect", return_value=GOOD_WEBHOOK.encode("utf-8")):
                self.assertEqual(store.load(), GOOD_WEBHOOK)

            unused_store = Mock()
            self.assertEqual(
                reporter.load_webhook({reporter.WEBHOOK_ENV: GOOD_WEBHOOK}, unused_store),
                GOOD_WEBHOOK,
            )
            unused_store.load.assert_not_called()

    def test_event_checkpoint_and_outbox_paths_cannot_alias(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            events = root / "events.csv"
            write_log(events, [])
            with self.assertRaisesRegex(reporter.ReporterError, "distinct"):
                reporter.EventLog(events, events)
            cursor = root / "cursor.json"
            with self.assertRaisesRegex(reporter.ReporterError, "distinct"):
                reporter.EventLog(events, cursor, cursor)

    def test_safe_print_falls_back_on_cp1252_console(self) -> None:
        stream = Cp1252Stream()
        reporter._safe_print("reporter ready \N{ROCKET}", stream=stream)
        self.assertIn("reporter ready", stream.value)
        self.assertIn(r"\U0001f680", stream.value)

    def test_cp1252_dry_run_redacts_and_prints_without_unicode_crash(self) -> None:
        stream = Cp1252Stream()
        reporter.DryRunClient(stream).send("ready \N{ROCKET} " + GOOD_WEBHOOK)
        self.assertIn("[DRY RUN]", stream.value)
        self.assertIn(r"\U0001f680", stream.value)
        self.assertNotIn("secret-token-value", stream.value)

    def test_nonfinite_retry_and_poll_arguments_are_rejected(self) -> None:
        parser = reporter.build_parser()
        for argv in (
            ["test", "--timeout", "nan"],
            ["test", "--max-backoff", "inf"],
            ["test", "--max-retry-window", "nan"],
            ["tail", "--poll-seconds", "nan"],
        ):
            with self.subTest(argv=argv):
                with self.assertRaises(reporter.ReporterError):
                    reporter._validate_args(parser.parse_args(argv))

    def test_single_instance_lock_rejects_second_holder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cursor = Path(directory) / "cursor.json"
            with reporter.ReporterLock(cursor):
                with self.assertRaisesRegex(reporter.ReporterError, "Another reporter"):
                    with reporter.ReporterLock(cursor):
                        self.fail("second lock unexpectedly succeeded")

    def test_source_has_no_trading_engine_or_order_submission_dependency(self) -> None:
        source = Path(reporter.__file__).read_text(encoding="utf-8")
        for forbidden in (
            "import paper_trading",
            "SubmitOrderUnmanaged",
            "CancelOrder(",
            "Flatten(",
            "NinjaTrader.Client",
        ):
            self.assertNotIn(forbidden, source)


if __name__ == "__main__":
    unittest.main()
