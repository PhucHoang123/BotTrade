# Discord paper-bot reporter

`discord_reporter.py` is a separate, read-only process for reporting selected
NinjaTrader adapter events. It reads `events.csv`; it does not import the
trading engine and cannot submit, cancel, or change an order. It starts in dry
run unless `--send` is present.

## What it reports

The reporter forwards short account-labeled entry fills, completed-trade P/L,
and important connection, lock, order-rejection, and data warnings. Setup,
protection, and individual exit events remain in NinjaTrader's local logs;
they do not each produce a Discord notification. Partial entry fills may
produce multiple entry notifications showing each actual fill.

Arbitrary NinjaTrader detail and unknown event types stay on the computer.
Discord mentions are disabled in every payload. Event IDs remain in the local
checkpoint and outbox, not in the short message. Delivery is at least once:
a crash after Discord confirms a message but before checkpointing can cause a
duplicate.

## Notification layout

Notifications use Discord embeds with separate `NY Strategy | Sim101` and
`All-day Strategy | SimAllDay` titles and understated colored borders. Discord
controls the embed background. Only explicitly allowed fields are displayed.
Long or short is shown only when the signal ID has the adapter's validated
format. Stop, target, and total position size are not inferred from incomplete
events.

```text
NY Strategy | Sim101
ENTRY
Long 2 MNQ @ 25,000.00
```

```text
All-day Strategy | SimAllDay
TRADE CLOSED
P/L: +$38.00 | Balance: $25,038.00
```

Gains include an explicit `+`; losses retain `-`. Connection failures, locks,
rejections, and account mismatch warnings are still reported with an alert
border. Discord's own message timestamp is available for notifications.

The native adapter does not currently write a STOP event or heartbeat. A
Discord `READY` or status message is therefore the **last recorded state**, not
proof that NinjaTrader and the strategy are still running. Disabling the
strategy may produce no reporter event, and an enable failure before the event
log opens may be visible only in NinjaScript Output. Keep NinjaTrader's Output
window and Strategies tab as the source of truth during supervised testing.

## Store the webhook privately

Create a webhook for the private Discord channel you want to use. Do not paste
the webhook into chat, source code, a Git file, or a PowerShell command where it
can enter command history.

From a PowerShell terminal in this repository, run:

```powershell
.\.venv\Scripts\python.exe .\discord_reporter.py configure
```

Paste the URL only at the hidden prompt. Windows DPAPI encrypts it for the
current Windows user, and the encrypted file is marked hidden at:

```text
%LOCALAPPDATA%\BotTrade\discord-reporter\discord-webhook.dpapi
```

The repository never receives the clear webhook. For a temporary process-only
override, `BOTTRADE_DISCORD_WEBHOOK_URL` may be set in the reporter process;
the environment value takes precedence over the DPAPI file. Avoid persistent
machine-wide environment variables.

Replace or remove the stored credential with:

```powershell
.\.venv\Scripts\python.exe .\discord_reporter.py configure --replace
.\.venv\Scripts\python.exe .\discord_reporter.py forget
```

## Verify before sending

These commands perform dry runs and do not contact Discord:

```powershell
.\.venv\Scripts\python.exe .\discord_reporter.py test
.\.venv\Scripts\python.exe .\discord_reporter.py status
.\.venv\Scripts\python.exe .\discord_reporter.py tail --once
```

The event log is normally discovered at:

```text
%USERPROFILE%\OneDrive\Documents\NinjaTrader 8\BotTrade\LucidProPrecisionFrontierPaper\events.csv
```

If necessary, pass `--events C:\full\path\events.csv` or set
`BOTTRADE_EVENT_LOG`. Checkpoints, the durable outbox, and the single-instance
lock always default beneath `%LOCALAPPDATA%\BotTrade\discord-reporter`; they do
not modify `events.csv` or the NinjaTrader ledger.

## Start supervised Discord reporting

First send one harmless confirmation:

```powershell
.\.venv\Scripts\python.exe .\discord_reporter.py test --send
```

Then keep this separate process open in its own PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -u .\discord_reporter.py tail --send
```

On its first run, the tailer checkpoints the end of the current file and sends
one status snapshot. It does not flood Discord with historical rows. Only use
`--from-start` when a replay of every old row is intentional. Stop the reporter
with **Ctrl+C**.

The default discovery path follows the primary `Sim101` `events.csv`. To run a
separate reporter for the exploratory account, start another process with the
explicit `SimAllDay.events.csv` path. Its checkpoint, durable outbox, and
single-instance lock are derived from that path and remain isolated from the
primary reporter.

The webhook client accepts only an exact HTTPS Discord webhook URL, refuses
redirects, sends with `wait=true`, and advances the checkpoint only after a
valid Discord message acknowledgement. It stops immediately on HTTP 401, 403,
or 404. Rate limits and transient failures use a bounded retry policy while
honoring Discord's complete `Retry-After` delay.

This reporter only changes where summaries are displayed. Shadow mode remains
non-ordering, and the current Simulated Data Feed remains random rather than a
meaningful forward-performance feed.
