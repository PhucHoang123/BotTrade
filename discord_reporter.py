"""Read-only Discord reporting for the NinjaTrader paper-adapter event log.

The reporter is deliberately a separate process. It can read ``events.csv``
and post a small allow-list of redacted summaries, but it has no broker,
account, order, or NinjaTrader control dependency. Dry-run is the default.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import getpass
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Callable, Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


WEBHOOK_ENV = "BOTTRADE_DISCORD_WEBHOOK_URL"
EVENT_LOG_ENV = "BOTTRADE_EVENT_LOG"
EVENT_HEADER = ("utc_time", "event", "signal", "detail")
CHECKPOINT_SCHEMA = 2
OUTBOX_SCHEMA = 1
MAX_RECORD_BYTES = 1_048_576
MAX_DISCORD_CONTENT = 1_900
MAX_ACK_BYTES = 65_536
RECENT_EVENT_LIMIT = 512
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_CREDENTIAL_MAGIC = b"BTD-DPAPI-1\0"
_DPAPI_ENTROPY = b"BotTrade Discord reporter credential v1"


class ReporterError(RuntimeError):
    """An operational error whose text is safe at the command-line boundary."""


class DeliveryError(ReporterError):
    """A webhook delivery failed or was not confirmed."""


@dataclass(frozen=True)
class EventRow:
    utc_time: str
    event: str
    signal: str
    detail: str


@dataclass(frozen=True)
class ReadRecord:
    row: EventRow
    start_offset: int
    end_offset: int
    raw_sha256: str
    event_id: str


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


@dataclass
class Checkpoint:
    schema: int
    event_path: str
    file_id: str
    offset: int
    prefix_sha256: str
    recent_event_ids: list[str] = field(default_factory=list)
    last_outbox_id: str = ""

    @classmethod
    def from_json(cls, raw: object, expected_path: Path) -> "Checkpoint":
        if not isinstance(raw, dict):
            raise ReporterError("The reporter checkpoint is not a JSON object.")
        required = {
            "schema",
            "event_path",
            "file_id",
            "offset",
            "prefix_sha256",
            "recent_event_ids",
            "last_outbox_id",
        }
        if set(raw) != required or raw.get("schema") != CHECKPOINT_SCHEMA:
            raise ReporterError("The reporter checkpoint has an unsupported shape or schema.")
        if raw.get("event_path") != str(expected_path.resolve()):
            raise ReporterError("The reporter checkpoint belongs to another event log.")
        if not isinstance(raw.get("file_id"), str) or not raw["file_id"]:
            raise ReporterError("The reporter checkpoint file identity is invalid.")
        if isinstance(raw.get("offset"), bool) or not isinstance(raw.get("offset"), int) or raw["offset"] < 0:
            raise ReporterError("The reporter checkpoint offset is invalid.")
        if not _is_sha256(raw.get("prefix_sha256")):
            raise ReporterError("The reporter checkpoint prefix hash is invalid.")
        recent = raw.get("recent_event_ids")
        if (
            not isinstance(recent, list)
            or len(recent) > RECENT_EVENT_LIMIT
            or any(not _is_sha256(item) for item in recent)
        ):
            raise ReporterError("The reporter checkpoint event history is invalid.")
        last_outbox_id = raw.get("last_outbox_id")
        if not isinstance(last_outbox_id, str) or (last_outbox_id and not _is_sha256(last_outbox_id)):
            raise ReporterError("The reporter checkpoint outbox identity is invalid.")
        return cls(
            schema=CHECKPOINT_SCHEMA,
            event_path=raw["event_path"],
            file_id=raw["file_id"],
            offset=raw["offset"],
            prefix_sha256=raw["prefix_sha256"],
            recent_event_ids=list(recent),
            last_outbox_id=last_outbox_id,
        )


@dataclass(frozen=True)
class OutboxMessage:
    schema: int
    event_path: str
    file_id: str
    target_offset: int
    prefix_sha256: str
    event_ids: list[str]
    message_id: str
    content: str

    @classmethod
    def from_json(cls, raw: object, expected_path: Path) -> "OutboxMessage":
        if not isinstance(raw, dict):
            raise ReporterError("The reporter outbox is not a JSON object.")
        required = {
            "schema",
            "event_path",
            "file_id",
            "target_offset",
            "prefix_sha256",
            "event_ids",
            "message_id",
            "content",
        }
        if set(raw) != required or raw.get("schema") != OUTBOX_SCHEMA:
            raise ReporterError("The reporter outbox has an unsupported shape or schema.")
        if raw.get("event_path") != str(expected_path.resolve()):
            raise ReporterError("The reporter outbox belongs to another event log.")
        if not isinstance(raw.get("file_id"), str) or not raw["file_id"]:
            raise ReporterError("The reporter outbox file identity is invalid.")
        target = raw.get("target_offset")
        if isinstance(target, bool) or not isinstance(target, int) or target < 0:
            raise ReporterError("The reporter outbox offset is invalid.")
        if not _is_sha256(raw.get("prefix_sha256")):
            raise ReporterError("The reporter outbox prefix hash is invalid.")
        event_ids = raw.get("event_ids")
        if not isinstance(event_ids, list) or not event_ids or any(not _is_sha256(item) for item in event_ids):
            raise ReporterError("The reporter outbox event identities are invalid.")
        if not _is_sha256(raw.get("message_id")):
            raise ReporterError("The reporter outbox message identity is invalid.")
        content = raw.get("content")
        if (
            not isinstance(content, str)
            or not content
            or len(content.encode("utf-8")) > MAX_DISCORD_CONTENT
            or redact_text(content) != content
        ):
            raise ReporterError("The reporter outbox content is invalid or unsafe.")
        return cls(
            schema=OUTBOX_SCHEMA,
            event_path=raw["event_path"],
            file_id=raw["file_id"],
            target_offset=target,
            prefix_sha256=raw["prefix_sha256"],
            event_ids=list(event_ids),
            message_id=raw["message_id"],
            content=content,
        )


_DISCORD_WEBHOOK_RE = re.compile(
    r"https://(?:canary\.|ptb\.)?discord(?:app)?\.com(?::443)?/api(?:/v\d+)?/webhooks/[^\s/]+/[^\s?#]+(?:\?[^\s]*)?",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|authorization|bot[_-]?token|password|secret|token|webhook(?:[_-]?url)?)\b"
    r"(\s*[:=]\s*)([^\s;,]+)"
)
_AUTHORIZATION_RE = re.compile(r"(?i)\b(authorization)\b(\s*[:=]\s*)([^\r\n;,]+)")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def redact_text(value: object) -> str:
    """Remove credential-shaped text before any console or Discord output."""

    text = str(value)
    text = _DISCORD_WEBHOOK_RE.sub("[REDACTED_WEBHOOK]", text)
    text = _AUTHORIZATION_RE.sub(lambda match: match.group(1) + match.group(2) + "[REDACTED]", text)
    text = _SECRET_ASSIGNMENT_RE.sub(lambda match: match.group(1) + match.group(2) + "[REDACTED]", text)
    return _CONTROL_RE.sub("?", text)


def _validate_webhook_url(url: str) -> str:
    if (
        not isinstance(url, str)
        or not url
        or url != url.strip()
        or not url.isascii()
        or any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in url)
    ):
        raise ReporterError("The Discord webhook is not a supported URL.")
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ReporterError("The Discord webhook is not a supported URL.") from exc
    allowed_hosts = {
        "discord.com",
        "canary.discord.com",
        "ptb.discord.com",
        "discordapp.com",
        "canary.discordapp.com",
        "ptb.discordapp.com",
    }
    if (
        parsed.scheme != "https"
        or parsed.hostname not in allowed_hosts
        or port not in {None, 443}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path.startswith("//")
        or "%" in parsed.path
    ):
        raise ReporterError("The Discord webhook is not a supported URL.")
    parts = parsed.path.split("/")
    if len(parts) == 5 and parts[1:3] == ["api", "webhooks"]:
        webhook_id, token = parts[3], parts[4]
    elif len(parts) == 6 and parts[1] == "api" and re.fullmatch(r"v\d{1,2}", parts[2]) and parts[3] == "webhooks":
        webhook_id, token = parts[4], parts[5]
    else:
        raise ReporterError("The Discord webhook is not a supported URL.")
    if not re.fullmatch(r"\d+", webhook_id) or not re.fullmatch(r"[A-Za-z0-9._-]{8,200}", token):
        raise ReporterError("The Discord webhook is not a supported URL.")
    return url


def _webhook_with_wait(url: str) -> str:
    parsed = urlsplit(_validate_webhook_url(url))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode({"wait": "true"}), ""))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file_pointer, code, message, headers, new_url):  # type: ignore[no-untyped-def]
        return None


def _secure_urlopen(request: Request, *, timeout: float) -> object:
    return build_opener(_NoRedirect()).open(request, timeout=timeout)


def local_state_dir(environ: Mapping[str, str] = os.environ) -> Path:
    value = environ.get("LOCALAPPDATA")
    if not value:
        if os.name == "nt":
            raise ReporterError("LOCALAPPDATA is unavailable; secure reporter state cannot be located.")
        value = str(Path.home() / ".local" / "state")
    return Path(value).expanduser().resolve() / "BotTrade" / "discord-reporter"


def default_credential_path(environ: Mapping[str, str] = os.environ) -> Path:
    return local_state_dir(environ) / "discord-webhook.dpapi"


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _blob_from_bytes(value: bytes) -> tuple[_DataBlob, object]:
    buffer = (ctypes.c_ubyte * len(value)).from_buffer_copy(value)
    return _DataBlob(len(value), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte))), buffer


def _dpapi_transform(value: bytes, *, protect: bool) -> bytes:
    if os.name != "nt":
        raise ReporterError("Windows DPAPI is required for the stored Discord credential.")
    input_blob, input_buffer = _blob_from_bytes(value)
    entropy_blob, entropy_buffer = _blob_from_bytes(_DPAPI_ENTROPY)
    output_blob = _DataBlob()
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    function.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    function.restype = wintypes.BOOL
    local_free = kernel32.LocalFree
    local_free.argtypes = [ctypes.c_void_p]
    local_free.restype = ctypes.c_void_p
    ok = function(
        ctypes.byref(input_blob),
        None,
        ctypes.byref(entropy_blob),
        None,
        None,
        0x1,  # CRYPTPROTECT_UI_FORBIDDEN
        ctypes.byref(output_blob),
    )
    _ = input_buffer, entropy_buffer
    if not ok:
        raise ReporterError("Windows DPAPI could not process the Discord credential.")
    try:
        return ctypes.string_at(output_blob.pbData, output_blob.cbData)
    finally:
        if output_blob.pbData:
            local_free(ctypes.cast(output_blob.pbData, ctypes.c_void_p))


def _dpapi_protect(value: bytes) -> bytes:
    return _dpapi_transform(value, protect=True)


def _dpapi_unprotect(value: bytes) -> bytes:
    return _dpapi_transform(value, protect=False)


def _mark_hidden(path: Path) -> None:
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    get_attributes = kernel32.GetFileAttributesW
    set_attributes = kernel32.SetFileAttributesW
    get_attributes.argtypes = [wintypes.LPCWSTR]
    get_attributes.restype = wintypes.DWORD
    set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    set_attributes.restype = wintypes.BOOL
    attributes = get_attributes(str(path))
    if attributes == 0xFFFFFFFF or not set_attributes(str(path), attributes | 0x2):
        raise ReporterError("The encrypted Discord credential could not be marked hidden.")


class CredentialStore:
    """A current-Windows-user DPAPI credential stored outside the repository."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = (path or default_credential_path()).resolve()

    def save(self, webhook_url: str) -> None:
        safe_url = _validate_webhook_url(webhook_url)
        encrypted = _CREDENTIAL_MAGIC + _dpapi_protect(safe_url.encode("utf-8"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(encrypted)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(temporary, 0o600)
            except OSError:
                pass
            _mark_hidden(temporary)
            os.replace(temporary, self.path)
        except (OSError, ReporterError) as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise ReporterError("The encrypted Discord credential could not be stored securely.") from exc

    def load(self) -> str:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError as exc:
            raise ReporterError("No stored Discord credential exists; run the configure command first.") from exc
        except OSError as exc:
            raise ReporterError("The encrypted Discord credential could not be read.") from exc
        if not raw.startswith(_CREDENTIAL_MAGIC) or len(raw) <= len(_CREDENTIAL_MAGIC):
            raise ReporterError("The encrypted Discord credential has an invalid format.")
        try:
            clear = _dpapi_unprotect(raw[len(_CREDENTIAL_MAGIC) :]).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ReporterError("The encrypted Discord credential could not be decoded.") from exc
        return _validate_webhook_url(clear)

    def delete(self) -> bool:
        try:
            self.path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise ReporterError("The encrypted Discord credential could not be removed.") from exc


def webhook_from_environment(environ: Mapping[str, str] = os.environ) -> str:
    value = environ.get(WEBHOOK_ENV)
    if not value:
        raise ReporterError(f"{WEBHOOK_ENV} is not set.")
    return _validate_webhook_url(value)


def load_webhook(environ: Mapping[str, str] = os.environ, store: CredentialStore | None = None) -> str:
    """Load an explicit environment override or the user-bound DPAPI value."""

    if WEBHOOK_ENV in environ:
        return webhook_from_environment(environ)
    return (store or CredentialStore()).load()


def _retry_after_seconds(error: HTTPError, body: bytes) -> float:
    candidates: list[float] = []
    header = error.headers.get("Retry-After") if error.headers else None
    if header:
        try:
            candidates.append(float(header))
        except ValueError:
            pass
    try:
        payload = json.loads(body.decode("utf-8"))
        retry_after = payload.get("retry_after") if isinstance(payload, dict) else None
        if isinstance(retry_after, (int, float)) and not isinstance(retry_after, bool):
            candidates.append(float(retry_after))
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    finite = [value for value in candidates if math.isfinite(value) and value >= 0]
    return max(finite, default=1.0)


def _truncate_utf8(value: str, maximum: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= maximum:
        return value
    return encoded[:maximum].decode("utf-8", errors="ignore")


def _safe_print(value: str, *, stream: io.TextIOBase = sys.stdout) -> None:
    try:
        print(value, file=stream)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        print(value.encode(encoding, errors="backslashreplace").decode(encoding), file=stream)


def _notification_embed(content: str) -> dict[str, object]:
    """Present one account's events in a Discord embed without changing the outbox."""
    blocks = content.split("\n\n")
    labels = [re.match(r"^(NY 1\.25R|NY|All-day|Paper) \| ", block) for block in blocks]
    if labels and all(match and match.group(1) == labels[0].group(1) for match in labels):
        bot = labels[0].group(1)
        description = "\n\n".join(block[match.end():] for block, match in zip(blocks, labels))
    else:
        # Existing durable outboxes from older versions remain deliverable.
        bot, description = "Paper", content
    title = {"NY": "NY Strategy | Sim101", "NY 1.25R": "NY 1.25R Research | SimNY125", "All-day": "All-day Strategy | SimAllDay", "Paper": "BotTrade | Paper"}[bot]
    color = 0xA64B45 if "**ALERT**" in description else {"NY": 0x3B647F, "NY 1.25R": 0x536D5D, "All-day": 0x74675A, "Paper": 0x59636E}[bot]
    return {"title": title, "description": description, "color": color}


class DiscordClient:
    """Minimal no-redirect Discord webhook client with bounded retries."""

    def __init__(
        self,
        webhook_url: str,
        *,
        timeout: float = 10.0,
        max_attempts: int = 4,
        max_backoff: float = 10.0,
        max_retry_window: float = 300.0,
        opener: Callable[..., object] = _secure_urlopen,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        numeric_values = (timeout, max_backoff, max_retry_window)
        if (
            any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric_values)
            or any(not math.isfinite(value) or value <= 0 for value in numeric_values)
            or timeout > 60
            or max_backoff > 60
            or max_retry_window > 900
            or isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or max_attempts < 1
            or max_attempts > 10
        ):
            raise ReporterError("Discord retry settings are outside the supported bounds.")
        self._url = _webhook_with_wait(webhook_url)
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.max_backoff = max_backoff
        self.max_retry_window = max_retry_window
        self._opener = opener
        self._sleep = sleeper

    def send(self, content: str) -> None:
        safe_content = _truncate_utf8(redact_text(content), MAX_DISCORD_CONTENT)
        payload = json.dumps(
            {"embeds": [_notification_embed(safe_content)], "allowed_mentions": {"parse": []}},
            ensure_ascii=False,
        ).encode("utf-8")
        waited = 0.0
        for attempt in range(1, self.max_attempts + 1):
            try:
                request = Request(
                    self._url,
                    data=payload,
                    headers={"Content-Type": "application/json", "User-Agent": "BotTrade-Discord-Reporter/1"},
                    method="POST",
                )
            except (ValueError, http.client.InvalidURL) as exc:
                raise DeliveryError("The validated Discord webhook could not form a safe request.") from exc
            status: int | None = None
            try:
                response = self._opener(request, timeout=self.timeout)
                try:
                    final_url = getattr(response, "geturl", lambda: self._url)()
                    if final_url != self._url:
                        raise DeliveryError("Discord delivery was redirected and was refused.")
                    response_status = getattr(response, "status", None)
                    if response_status is None:
                        response_status = response.getcode()
                    status = int(response_status)
                    body = response.read(MAX_ACK_BYTES + 1)
                finally:
                    close = getattr(response, "close", None)
                    if close:
                        close()
                if status == 200 and len(body) <= MAX_ACK_BYTES:
                    try:
                        acknowledgement = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        acknowledgement = None
                    if (
                        isinstance(acknowledgement, dict)
                        and isinstance(acknowledgement.get("id"), str)
                        and re.fullmatch(r"\d+", acknowledgement["id"])
                    ):
                        return
                    raise DeliveryError("Discord returned an invalid delivery acknowledgement.")
                transient = status in {408, 425, 429} or status >= 500
                delay = min(2 ** (attempt - 1), self.max_backoff)
            except HTTPError as exc:
                status = exc.code
                body = exc.read(4096)
                transient = status in {408, 425, 429} or 500 <= status < 600
                delay = (
                    _retry_after_seconds(exc, body)
                    if status == 429
                    else min(2 ** (attempt - 1), self.max_backoff)
                )
            except (URLError, TimeoutError, OSError, http.client.HTTPException):
                transient = True
                delay = min(2 ** (attempt - 1), self.max_backoff)
            if not transient or status in {401, 403, 404} or attempt >= self.max_attempts:
                label = f"HTTP {status}" if status is not None else "network error"
                raise DeliveryError(f"Discord delivery failed after {attempt} attempt(s): {label}.")
            # Discord's Retry-After is honored in full. max_backoff applies only
            # to local exponential delays; the total sleep window stays bounded.
            if not math.isfinite(delay) or delay < 0 or waited + delay > self.max_retry_window:
                raise DeliveryError("Discord retry delay exceeds the configured total retry window.")
            self._sleep(delay)
            waited += delay
        raise DeliveryError("Discord delivery failed.")


class DryRunClient:
    """Print redacted payloads locally without loading any webhook credential."""

    def __init__(self, stream: io.TextIOBase = sys.stdout) -> None:
        self.stream = stream

    def send(self, content: str) -> None:
        _safe_print("[DRY RUN] " + redact_text(content), stream=self.stream)


def _file_identity(path: Path) -> str:
    stat = path.stat()
    base = f"{stat.st_dev}:{stat.st_ino}"
    if os.name == "nt":
        base += f":{stat.st_ctime_ns}"
    return base


def _complete_csv_records(data: bytes, base_offset: int) -> tuple[list[tuple[bytes, int, int]], int]:
    """Split newline-terminated CSV records without consuming a partial append."""

    records: list[tuple[bytes, int, int]] = []
    in_quotes = False
    start = 0
    index = 0
    while index < len(data):
        byte = data[index]
        if byte == 0x22:
            if in_quotes and index + 1 < len(data) and data[index + 1] == 0x22:
                index += 2
                continue
            in_quotes = not in_quotes
        elif byte == 0x0A and not in_quotes:
            end = index + 1
            records.append((data[start:end], base_offset + start, base_offset + end))
            start = end
        index += 1
    return records, base_offset + start


def _parse_record(raw: bytes) -> tuple[str, ...]:
    if len(raw) > MAX_RECORD_BYTES:
        raise ReporterError("The NinjaTrader event log contains an oversized CSV record.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ReporterError("The NinjaTrader event log is not valid UTF-8.") from exc
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise ReporterError("The NinjaTrader event log contains malformed CSV.") from exc
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ReporterError("The NinjaTrader event log contains an invalid four-column record.")
    return tuple(rows[0])


def _atomic_json(path: Path, value: object, description: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)
    except OSError as exc:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise ReporterError(f"The reporter {description} could not be saved atomically.") from exc


class EventLog:
    def __init__(self, path: Path, checkpoint_path: Path, outbox_path: Path | None = None) -> None:
        self.path = path.resolve()
        self.checkpoint_path = checkpoint_path.resolve()
        self.outbox_path = (outbox_path or default_outbox(checkpoint_path)).resolve()
        if len({self.path, self.checkpoint_path, self.outbox_path}) != 3:
            raise ReporterError("Event log, checkpoint, and outbox paths must be distinct.")

    def _prefix_hash(self, offset: int) -> str:
        digest = hashlib.sha256()
        remaining = offset
        with self.path.open("rb") as handle:
            while remaining:
                chunk = handle.read(min(remaining, 65_536))
                if not chunk:
                    raise ReporterError("The NinjaTrader event log changed while it was being read.")
                digest.update(chunk)
                remaining -= len(chunk)
        return digest.hexdigest()

    def _validate_header(self) -> None:
        with self.path.open("rb") as handle:
            data = handle.read(4096)
        records, _ = _complete_csv_records(data, 0)
        if not records:
            raise ReporterError("The NinjaTrader event log header is invalid or incomplete.")
        try:
            parsed = _parse_record(records[0][0])
        except ReporterError as exc:
            raise ReporterError("The NinjaTrader event log header is invalid.") from exc
        if parsed != EVENT_HEADER:
            raise ReporterError("The NinjaTrader event log header is invalid.")

    def _last_complete_offset(self) -> int:
        data = self.path.read_bytes()
        records, complete_end = _complete_csv_records(data, 0)
        if not records or _parse_record(records[0][0]) != EVENT_HEADER:
            raise ReporterError("The NinjaTrader event log header is invalid.")
        for index, (raw, _, _) in enumerate(records[1:], start=1):
            parsed = _parse_record(raw)
            if parsed == EVENT_HEADER:
                raise ReporterError(f"The NinjaTrader event log contains an embedded header at record {index}.")
        return complete_end

    def load_checkpoint(self, *, from_start: bool) -> Checkpoint:
        if not self.path.is_file():
            raise ReporterError(f"Event log not found: {self.path}")
        self._validate_header()
        if self.checkpoint_path.exists():
            try:
                raw = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ReporterError("The reporter checkpoint cannot be read safely.") from exc
            return Checkpoint.from_json(raw, self.path)
        identity = _file_identity(self.path)
        offset = 0 if from_start else self._last_complete_offset()
        return Checkpoint(
            CHECKPOINT_SCHEMA,
            str(self.path),
            identity,
            offset,
            self._prefix_hash(offset),
            [],
            "",
        )

    def _reset_if_rewritten(self, checkpoint: Checkpoint) -> None:
        size = self.path.stat().st_size
        identity = _file_identity(self.path)
        consistent = identity == checkpoint.file_id and size >= checkpoint.offset
        if consistent:
            consistent = self._prefix_hash(checkpoint.offset) == checkpoint.prefix_sha256
        if not consistent:
            self._validate_header()
            checkpoint.file_id = identity
            checkpoint.offset = 0
            checkpoint.prefix_sha256 = _EMPTY_SHA256
            checkpoint.last_outbox_id = ""

    def read(self, checkpoint: Checkpoint) -> list[ReadRecord]:
        if not self.path.is_file():
            raise ReporterError(f"Event log not found: {self.path}")
        self._reset_if_rewritten(checkpoint)
        size = self.path.stat().st_size
        available = size - checkpoint.offset
        if available <= 0:
            return []
        with self.path.open("rb") as handle:
            handle.seek(checkpoint.offset)
            data = handle.read(min(available, MAX_RECORD_BYTES + 1))
        records, complete_end = _complete_csv_records(data, checkpoint.offset)
        if not records and len(data) > MAX_RECORD_BYTES:
            raise ReporterError("The event log has an oversized or unterminated CSV record.")
        result: list[ReadRecord] = []
        for index, (raw, start_offset, end_offset) in enumerate(records):
            parsed = _parse_record(raw)
            if parsed == EVENT_HEADER:
                if checkpoint.offset == 0 and index == 0:
                    continue
                raise ReporterError("The NinjaTrader event log contains an unexpected embedded header.")
            raw_hash = hashlib.sha256(raw).hexdigest()
            event_id = hashlib.sha256(
                f"{checkpoint.file_id}:{start_offset}:{raw_hash}".encode("ascii")
            ).hexdigest()
            result.append(ReadRecord(EventRow(*parsed), start_offset, end_offset, raw_hash, event_id))
        if not result and complete_end > checkpoint.offset:
            checkpoint.offset = complete_end
            checkpoint.prefix_sha256 = self._prefix_hash(complete_end)
        return result

    def validate_records(self, checkpoint: Checkpoint, records: Sequence[ReadRecord]) -> str:
        """Confirm that rows still belong to the exact append-only snapshot read."""

        if not records or _file_identity(self.path) != checkpoint.file_id:
            raise ReporterError("The NinjaTrader event log changed before it could be checkpointed.")
        if self._prefix_hash(checkpoint.offset) != checkpoint.prefix_sha256:
            raise ReporterError("The NinjaTrader event log prefix changed before it could be checkpointed.")
        with self.path.open("rb") as handle:
            for record in records:
                handle.seek(record.start_offset)
                raw = handle.read(record.end_offset - record.start_offset)
                if hashlib.sha256(raw).hexdigest() != record.raw_sha256:
                    raise ReporterError("A NinjaTrader event row changed before it could be checkpointed.")
        return self._prefix_hash(records[-1].end_offset)

    def save_checkpoint(self, checkpoint: Checkpoint, *, expected_prefix: str | None = None) -> None:
        if checkpoint.event_path != str(self.path):
            raise ReporterError("The reporter refused to save a checkpoint for another event log.")
        actual_prefix = self._prefix_hash(checkpoint.offset)
        if expected_prefix is not None and actual_prefix != expected_prefix:
            raise ReporterError("The NinjaTrader event log changed before the checkpoint was saved.")
        checkpoint.prefix_sha256 = actual_prefix
        _atomic_json(self.checkpoint_path, asdict(checkpoint), "checkpoint")

    def load_outbox(self) -> OutboxMessage | None:
        if not self.outbox_path.exists():
            return None
        try:
            raw = json.loads(self.outbox_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReporterError("The reporter outbox cannot be read safely.") from exc
        return OutboxMessage.from_json(raw, self.path)

    def save_outbox(self, outbox: OutboxMessage) -> None:
        # Validate the exact representation we are about to make durable. This
        # prevents the reporter from writing an outbox it cannot load on restart.
        OutboxMessage.from_json(asdict(outbox), self.path)
        _atomic_json(self.outbox_path, asdict(outbox), "outbox")

    def remove_outbox(self) -> None:
        try:
            self.outbox_path.unlink(missing_ok=True)
        except OSError as exc:
            raise ReporterError("The delivered reporter outbox could not be removed.") from exc

    def finalize_outbox(self, checkpoint: Checkpoint, outbox: OutboxMessage) -> None:
        current_identity = _file_identity(self.path)
        current_size = self.path.stat().st_size
        same_generation = current_identity == outbox.file_id and current_size >= outbox.target_offset
        if same_generation:
            same_generation = self._prefix_hash(outbox.target_offset) == outbox.prefix_sha256
        if same_generation:
            checkpoint.file_id = outbox.file_id
            checkpoint.offset = outbox.target_offset
            checkpoint.prefix_sha256 = outbox.prefix_sha256
        else:
            self._validate_header()
            checkpoint.file_id = current_identity
            checkpoint.offset = 0
            checkpoint.prefix_sha256 = _EMPTY_SHA256
        _append_recent(checkpoint, outbox.event_ids)
        checkpoint.last_outbox_id = outbox.message_id
        self.save_checkpoint(checkpoint, expected_prefix=checkpoint.prefix_sha256)
        self.remove_outbox()


class ReporterLock:
    """Single-process guard for one event-log/destination state stream."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.path = checkpoint_path.with_name(checkpoint_path.name + ".lock")
        self.handle: io.TextIOWrapper | None = None

    def __enter__(self) -> "ReporterLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+", encoding="ascii")
        self.handle.seek(0)
        if self.path.stat().st_size == 0:
            self.handle.write("0")
            self.handle.flush()
            self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, BlockingIOError) as exc:
            self.handle.close()
            self.handle = None
            raise ReporterError("Another reporter is already using this event stream and destination.") from exc
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if self.handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        finally:
            self.handle.close()
            self.handle = None


def _detail_fields(detail: str) -> tuple[list[str], dict[str, str]]:
    bare: list[str] = []
    fields: dict[str, str] = {}
    for part in detail.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
            normalized = key.strip().lower()
            if re.fullmatch(r"[a-z_]{1,32}", normalized):
                fields[normalized] = value.strip()
        else:
            bare.append(part)
    return bare, fields


def _decimal(value: str | None) -> Decimal | None:
    if value is None or len(value) > 32 or not re.fullmatch(r"-?\d+(?:\.\d{1,8})?", value):
        return None
    try:
        result = Decimal(value)
    except InvalidOperation:
        return None
    return result if result.is_finite() and abs(result) <= Decimal("1000000000000") else None


def _money(value: str | None) -> str:
    number = _decimal(value)
    return f"${number:,.2f}" if number is not None else "unavailable"


def _signed_money(value: str | None) -> str:
    number = _decimal(value)
    if number is None:
        return "unavailable"
    if number > 0:
        return f"+${number:,.2f}"
    if number < 0:
        return f"-${abs(number):,.2f}"
    return "$0.00"


def _price(value: str | None) -> str:
    number = _decimal(value)
    return f"{number:,.2f}" if number is not None else "unavailable"


def _quantity(value: str | None) -> str:
    return value if value is not None and re.fullmatch(r"[1-5]", value) else "unavailable"


def _safe_signal(value: str) -> str:
    return value if re.fullmatch(r"[A-Za-z0-9_.:+-]{1,96}", value) else ""


def _discord_time(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        utc = parsed.astimezone(timezone.utc)
        return f"<t:{int(utc.timestamp())}:f> · {utc.strftime('%Y-%m-%d %H:%M UTC')}"
    except (OverflowError, OSError, ValueError):
        return "unknown time"


def _entry_fields(detail: str) -> tuple[str, str]:
    match = re.fullmatch(r"([1-5])@(-?\d+(?:\.\d{1,8})?)", detail.strip())
    if not match:
        return "unavailable", "unavailable"
    return match.group(1), _price(match.group(2))


def _account(value: str | None) -> str:
    return value if value in {"Sim101", "SimAllDay", "SimNY125"} else ""


def _mode(value: str | None) -> str:
    return {"shadow": "Shadow", "paper": "Paper orders", "signals_only": "Signals only"}.get(
        value or "", "Unknown mode"
    )


def _terminal(value: str | None) -> str:
    return {
        "unfinished": "Running",
        "passed": "Passed",
        "breached": "Breached",
        "protected_halt": "Safety halt",
    }.get(value or "", "Unknown")


def _bot_label(path: Path) -> str:
    """Derive the identity from the configured event log, never its contents."""
    return {"events.csv": "NY", "simallday.events.csv": "All-day", "simny125.events.csv": "NY 1.25R"}.get(path.name.lower(), "Paper")


def format_event(row: EventRow, bot: str = "Paper") -> str | None:
    """Format only explicitly allowed fields; arbitrary detail never leaves the PC."""

    name = row.event.strip().upper()
    bare, fields = _detail_fields(row.detail)
    signal = _safe_signal(row.signal)
    bot = bot if bot in {"NY", "NY 1.25R", "All-day", "Paper"} else "Paper"

    # Each execution may be a partial fill; report the actual quantity filled,
    # never infer side, total position, target or stop from incomplete events.
    if name in {"ENTRY_FILL", "SHADOW_ENTRY"}:
        quantity, price = _entry_fields(row.detail)
        kind = "Shadow entry" if name == "SHADOW_ENTRY" else "Entry"
        match = re.fullmatch(r"(?:PFM|PFN)_\d{8}_\d{4}_[TC]([LS])", signal)
        direction = {"L": "Long ", "S": "Short "}.get(match.group(1), "") if match else ""
        return f"{bot} | **{kind.upper()}**\n{direction}{quantity} MNQ @ {price}"
    if name == "LEDGER_CLOSE":
        source = bare[0] if bare else ""
        mode = "SHADOW TRADE CLOSED" if source.startswith("shadow:") else "TRADE CLOSED"
        terminal = fields.get("terminal")
        status = f" | {_terminal(terminal)}" if terminal in {"passed", "breached", "protected_halt"} else ""
        return f"{bot} | **{mode}**\nP/L: {_signed_money(fields.get('net'))} | Balance: {_money(fields.get('cash'))}{status}"
    if name == "START":
        account = _account(fields.get("account"))
        identity = {"Sim101": "NY", "SimAllDay": "All-day", "SimNY125": "NY 1.25R"}.get(account, bot)
        return f"{identity} | **STARTED**\n{_mode(fields.get('mode'))}; awaiting connection"
    if name == "PROFIT_STOP":
        return f"{bot} | **PROFIT STOP**\nSession profit target reached; no new entries today."
    if name == "NEWS_BLOCKED":
        if bare and bare[0] == "news_window":
            return None
        return f"{bot} | **ALERT**\nNews calendar unavailable or stale — entries blocked."
    alerts = {
        "CONNECTION_READY": ("CONNECTION", "Ready"),
        "CONNECTION_RECOVERED": ("CONNECTION", "Recovered"),
        "CONNECTION_LOSS": ("ALERT", "Connection lost — check NinjaTrader"),
        "LOCKED": ("ALERT", "Locked — new entries blocked"),
        "ORDER_REJECTED": ("ALERT", "Order rejected — check NinjaTrader"),
        "ACCOUNT_CASH_MISMATCH": ("ALERT", "Balance mismatch — reconcile account"),
        "DATA_SESSION_BLOCKED": ("ALERT", "Data blocked — check NinjaTrader"),
        "SHADOW_REJECT": ("ALERT", "Shadow order rejected"),
        "SHADOW_ENTRY_MISSED": ("ALERT", "Shadow entry missed"),
        "ENTRY_CANCELLED_FLAT": ("ALERT", "Entry cancelled — account flat"),
    }
    if name in alerts:
        category, label = alerts[name]
        return f"{bot} | **{category}**\n{label}"
    return None


def _append_recent(checkpoint: Checkpoint, event_ids: Iterable[str]) -> None:
    checkpoint.recent_event_ids.extend(event_ids)
    checkpoint.recent_event_ids = checkpoint.recent_event_ids[-RECENT_EVENT_LIMIT:]


def _message_id(event_log: EventLog, records: Sequence[ReadRecord], content: str) -> str:
    material = "|".join(
        [str(event_log.path), records[0].event_id, records[-1].event_id, hashlib.sha256(content.encode("utf-8")).hexdigest()]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _recover_outbox(event_log: EventLog, checkpoint: Checkpoint, client: object) -> None:
    outbox = event_log.load_outbox()
    if outbox is None:
        return
    if checkpoint.last_outbox_id == outbox.message_id:
        event_log.remove_outbox()
        return
    client.send(outbox.content)
    event_log.finalize_outbox(checkpoint, outbox)


def _commit_batch(
    event_log: EventLog,
    checkpoint: Checkpoint,
    client: object,
    records: Sequence[ReadRecord],
    lines: Sequence[str],
) -> None:
    if not records:
        return
    if not lines:
        target_prefix = event_log.validate_records(checkpoint, records)
        checkpoint.offset = records[-1].end_offset
        checkpoint.prefix_sha256 = target_prefix
        _append_recent(checkpoint, (record.event_id for record in records))
        event_log.save_checkpoint(checkpoint, expected_prefix=target_prefix)
        return
    content = "\n\n".join(lines)
    target_prefix = event_log.validate_records(checkpoint, records)
    outbox = OutboxMessage(
        schema=OUTBOX_SCHEMA,
        event_path=str(event_log.path),
        file_id=checkpoint.file_id,
        target_offset=records[-1].end_offset,
        prefix_sha256=target_prefix,
        event_ids=[record.event_id for record in records],
        message_id=_message_id(event_log, records, content),
        content=content,
    )
    event_log.save_outbox(outbox)
    client.send(content)
    event_log.finalize_outbox(checkpoint, outbox)


def process_available(event_log: EventLog, checkpoint: Checkpoint, client: object) -> int:
    """Process complete rows with a durable at-least-once delivery outbox."""

    _recover_outbox(event_log, checkpoint, client)
    records = event_log.read(checkpoint)
    if not records:
        event_log.save_checkpoint(checkpoint, expected_prefix=checkpoint.prefix_sha256)
        return 0
    known = set(checkpoint.recent_event_ids)
    pending_lines: list[str] = []
    pending_records: list[ReadRecord] = []
    processed = 0

    def flush() -> None:
        nonlocal processed
        if not pending_records:
            return
        _commit_batch(event_log, checkpoint, client, pending_records, pending_lines)
        processed += len(pending_records)
        known.update(record.event_id for record in pending_records)
        pending_lines.clear()
        pending_records.clear()

    for record in records:
        formatted = None if record.event_id in known else format_event(record.row, _bot_label(event_log.path))
        line = formatted or ""
        projected = len("\n\n".join([*pending_lines, line]).encode("utf-8")) if line else 0
        if pending_lines and line and projected > MAX_DISCORD_CONTENT:
            flush()
        pending_records.append(record)
        if line:
            pending_lines.append(line)
    flush()
    return processed


def build_status(rows: Sequence[EventRow], bot: str = "Paper") -> str:
    if not rows:
        return f"{bot} | **STATUS**\nNo complete events recorded; no heartbeat."
    latest_start: EventRow | None = None
    latest_connection: EventRow | None = None
    latest_lock: EventRow | None = None
    latest_ledger: EventRow | None = None
    for row in rows:
        name = row.event.strip().upper()
        if name == "START":
            latest_start = row
            latest_connection = None
            latest_lock = None
            latest_ledger = None
        elif name in {"CONNECTION_READY", "CONNECTION_RECOVERED", "CONNECTION_WAIT", "CONNECTION_PAUSED", "CONNECTION_LOSS"}:
            latest_connection = row
        elif name == "LOCKED":
            latest_lock = row
        elif name in {"LEDGER_CLOSE", "SESSION_ROLLOVER"}:
            latest_ledger = row
    if latest_lock:
        state = "LOCKED"
    elif latest_connection and latest_connection.event.strip().upper() in {"CONNECTION_READY", "CONNECTION_RECOVERED"}:
        state = "READY"
    else:
        state = "WAITING"
    start_fields: dict[str, str] = {}
    if latest_start:
        _, start_fields = _detail_fields(latest_start.detail)
    mode = start_fields.get("mode", "unknown")
    if mode not in {"shadow", "paper", "signals_only"}:
        mode = "unknown"
    account = _account(start_fields.get("account"))
    identity = {"Sim101": "NY", "SimAllDay": "All-day", "SimNY125": "NY 1.25R"}.get(account, bot if bot in {"NY", "NY 1.25R", "All-day", "Paper"} else "Paper")
    parts = [f"{identity} | **LAST STATUS: {state.title()}**\n{_mode(mode)}"]
    if latest_ledger:
        _, ledger_fields = _detail_fields(latest_ledger.detail)
        parts.append(f"Balance {_money(ledger_fields.get('cash'))} | Floor {_money(ledger_fields.get('floor'))}")
        if latest_ledger.event.strip().upper() == "LEDGER_CLOSE":
            terminal = ledger_fields.get('terminal')
            if terminal in {"passed", "breached", "protected_halt"}:
                parts.append(_terminal(terminal))
    parts.append(f"-# Last recorded {_discord_time(rows[-1].utc_time)}; no heartbeat.")
    return "\n".join(part for part in parts if part)


def read_all_events(path: Path) -> list[EventRow]:
    path = path.resolve()
    if not path.is_file():
        raise ReporterError(f"Event log not found: {path}")
    data = path.read_bytes()
    records, _ = _complete_csv_records(data, 0)
    if not records:
        raise ReporterError("The NinjaTrader event log header is invalid.")
    try:
        header = _parse_record(records[0][0])
    except ReporterError as exc:
        raise ReporterError("The NinjaTrader event log header is invalid.") from exc
    if header != EVENT_HEADER:
        raise ReporterError("The NinjaTrader event log header is invalid.")
    rows: list[EventRow] = []
    for index, (raw, _, _) in enumerate(records):
        parsed = _parse_record(raw)
        if index == 0:
            continue
        if parsed == EVENT_HEADER:
            raise ReporterError("The NinjaTrader event log contains an unexpected embedded header.")
        rows.append(EventRow(*parsed))
    return rows


def discover_event_log(environ: Mapping[str, str] = os.environ) -> Path:
    override = environ.get(EVENT_LOG_ENV)
    if override:
        return Path(override).expanduser()
    home = Path.home()
    relative = Path("NinjaTrader 8") / "BotTrade" / "LucidProPrecisionFrontierPaper" / "events.csv"
    candidates = [home / "OneDrive" / "Documents" / relative, home / "Documents" / relative]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def default_checkpoint(event_path: Path, *, send: bool) -> Path:
    mode = "send" if send else "dry-run"
    event_key = hashlib.sha256(str(event_path.resolve()).encode("utf-8")).hexdigest()[:16]
    return local_state_dir() / f"{event_key}.{mode}.checkpoint.json"


def default_outbox(checkpoint_path: Path) -> Path:
    stem = checkpoint_path.name.removesuffix(".checkpoint.json")
    return checkpoint_path.with_name(stem + ".outbox.json")


def _client_from_args(args: argparse.Namespace) -> DiscordClient | DryRunClient:
    if not args.send:
        return DryRunClient()
    return DiscordClient(
        load_webhook(),
        timeout=args.timeout,
        max_attempts=args.max_attempts,
        max_backoff=args.max_backoff,
        max_retry_window=args.max_retry_window,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only Discord reporter for LucidProPrecisionFrontierPaper events.csv"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    configure = subparsers.add_parser("configure", help="Store a Discord webhook with Windows DPAPI")
    configure.add_argument("--replace", action="store_true", help="Replace an existing stored credential")
    subparsers.add_parser("forget", help="Remove the stored DPAPI credential")

    def add_common(command: argparse.ArgumentParser) -> None:
        command.add_argument("--events", type=Path, default=None, help="Path to NinjaTrader events.csv")
        command.add_argument("--send", action="store_true", help="Actually post; otherwise print a dry run")
        command.add_argument("--timeout", type=float, default=10.0)
        command.add_argument("--max-attempts", type=int, default=4)
        command.add_argument("--max-backoff", type=float, default=10.0)
        command.add_argument("--max-retry-window", type=float, default=300.0)

    tail = subparsers.add_parser("tail", help="Tail newly appended event rows")
    add_common(tail)
    tail.add_argument("--once", action="store_true", help="Process currently available rows, then exit")
    tail.add_argument("--from-start", action="store_true", help="For a brand-new state file, include old rows")
    tail.add_argument("--poll-seconds", type=float, default=2.0)

    status = subparsers.add_parser("status", help="Print or send a one-shot status snapshot")
    add_common(status)
    test = subparsers.add_parser("test", help="Print or send one harmless test message")
    add_common(test)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.command in {"configure", "forget"}:
        return
    for name in ("timeout", "max_backoff", "max_retry_window"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ReporterError(f"--{name.replace('_', '-')} must be a positive finite number.")
    if args.timeout > 60 or args.max_backoff > 60 or args.max_retry_window > 900:
        raise ReporterError("Discord timeout or retry limits exceed the supported bounds.")
    if isinstance(args.max_attempts, bool) or args.max_attempts < 1 or args.max_attempts > 10:
        raise ReporterError("--max-attempts must be between 1 and 10.")
    if args.command == "tail" and (
        isinstance(args.poll_seconds, bool)
        or not math.isfinite(args.poll_seconds)
        or args.poll_seconds < 0.25
        or args.poll_seconds > 60
    ):
        raise ReporterError("--poll-seconds must be between 0.25 and 60.")


def run(args: argparse.Namespace) -> int:
    _validate_args(args)
    if args.command == "configure":
        store = CredentialStore()
        if store.path.exists() and not args.replace:
            raise ReporterError("A stored Discord credential already exists; use configure --replace to replace it.")
        value = getpass.getpass("Paste the Discord webhook URL (input hidden): ")
        store.save(value)
        _safe_print(f"Encrypted Discord credential stored for this Windows user at {store.path}")
        return 0
    if args.command == "forget":
        removed = CredentialStore().delete()
        _safe_print("Stored Discord credential removed." if removed else "No stored Discord credential was present.")
        return 0

    client = _client_from_args(args)
    if args.command == "test":
        client.send(
            "Paper | **REPORTER TEST**\nDiscord reporting works. No trading action was taken."
        )
        return 0

    event_path = (args.events or discover_event_log()).expanduser()
    if args.command == "status":
        client.send(build_status(read_all_events(event_path), _bot_label(event_path)))
        return 0

    checkpoint_path = default_checkpoint(event_path, send=args.send)
    event_log = EventLog(event_path, checkpoint_path, default_outbox(checkpoint_path))
    with ReporterLock(checkpoint_path):
        new_checkpoint = not checkpoint_path.exists()
        checkpoint = event_log.load_checkpoint(from_start=args.from_start)
        if new_checkpoint and not args.from_start:
            # Persist EOF first: a failed connection-status post must not turn a
            # later restart into a historical replay.
            event_log.save_checkpoint(checkpoint, expected_prefix=checkpoint.prefix_sha256)
            client.send(
                build_status(read_all_events(event_path), _bot_label(event_path))
            )
        while True:
            process_available(event_log, checkpoint, client)
            if args.once:
                return 0
            time.sleep(args.poll_seconds)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except KeyboardInterrupt:
        _safe_print("Reporter stopped.", stream=sys.stderr)
        return 130
    except ReporterError as exc:
        _safe_print("Reporter error: " + redact_text(exc), stream=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
