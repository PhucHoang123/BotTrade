param([Parameter(Mandatory=$true)][string]$AssemblyPath,
      [Parameter(Mandatory=$true)][string]$TestDirectory)

$ErrorActionPreference = 'Stop'
[void][System.Reflection.Assembly]::LoadFrom('C:\Program Files\NinjaTrader 8\bin\NinjaTrader.Core.dll')
[void][System.Reflection.Assembly]::LoadFrom('C:\Program Files\NinjaTrader 8\bin\NinjaTrader.Gui.dll')
[void][System.Reflection.Assembly]::LoadFrom('C:\Users\phucm\OneDrive\Documents\NinjaTrader 8\bin\Custom\NinjaTrader.Custom.dll')
[void][System.Reflection.Assembly]::LoadFrom($AssemblyPath)
$policy=[NinjaTrader.NinjaScript.Strategies.NY125PaperPolicy]
$news=[NinjaTrader.NinjaScript.Strategies.NY125NewsPolicy]
$policy::AssertParityInvariants()
if (-not $policy::AccountMatchesMode('SimNY125',$false) -or $policy::AccountMatchesMode('Sim101',$false) -or $policy::AccountMatchesMode('SimNY125',$true)) { throw 'Account isolation failed' }
if ($policy::ProfitStopReached(25299.99,25000) -or -not $policy::ProfitStopReached(25300,25000) -or $policy::ProfitStopReached(25300,25300)) { throw 'Profit stop boundary failed' }
if ($policy::TrendTarget(100,90,1,0.25) -ne 112.5 -or $policy::TrendTarget(100,110,-1,0.25) -ne 87.5 -or $policy::TrendTarget(100,99.75,1,0.25) -ne 100.25) { throw 'Target rounding failed' }
New-Item -ItemType Directory -Force -Path $TestDirectory | Out-Null
$file=Join-Path $TestDirectory 'reviewed-news-test.txt'
$now=[DateTime]::Parse('2026-11-06T14:30:00Z').ToUniversalTime()
$signal=[DateTime]::new(2026,11,6,9,30,0,[DateTimeKind]::Unspecified)
function Check-Calendar([string]$Contents,[DateTime]$Signal,[DateTime]$Now,[bool]$Expected,[string]$ExpectedReason) {
    [IO.File]::WriteAllText($file,$Contents,[Text.UTF8Encoding]::new($false))
    $reason=''
    $actual=$news::CanEnter($Signal,$Now,$file,[ref]$reason)
    if ($actual -ne $Expected -or $reason -ne $ExpectedReason) { throw "Calendar check failed: expected $Expected/$ExpectedReason, got $actual/$reason" }
}
$header="schema=1`nfor_date=2026-11-06`nverified_utc=2026-11-06T12:00:00Z`nreviewed=CPI,NFP`n"
Check-Calendar ($header+"event=NFP|2026-11-06T13:30:00Z`n") $signal $now $false 'news_window'
Check-Calendar ($header+"event=NFP|2026-11-06T13:30:00Z`n") ([DateTime]::new(2026,11,6,10,30,0)) $now $false 'news_window'
Check-Calendar ($header+"event=NFP|2026-11-06T13:30:00Z`n") ([DateTime]::new(2026,11,6,10,31,0)) $now $true 'clear'
Check-Calendar $header $signal $now $true 'clear'
Check-Calendar ($header -replace '2026-11-06T12:00:00Z','2026-11-05T12:00:00Z') $signal $now $false 'calendar_stale'
Check-Calendar ($header -replace '2026-11-06T12:00:00Z','2026-11-06T15:00:00Z') $signal $now $false 'calendar_stale'
Check-Calendar ($header -replace 'for_date=2026-11-06','for_date=2026-11-05') $signal $now $false 'calendar_wrong_date'
Check-Calendar ($header -replace 'reviewed=CPI,NFP','reviewed=CPI') $signal $now $false 'calendar_invalid'
Check-Calendar ($header+"event=FOMC|2026-11-06T13:30:00Z`n") $signal $now $false 'calendar_invalid'
Check-Calendar ($header+"event=NFP|2026-11-06T13:30:00Z`nevent=NFP|2026-11-06T13:30:00Z`n") ([DateTime]::new(2026,11,6,10,31,0)) $now $false 'calendar_invalid'
$reason=''
$missing=$news::CanEnter($signal,$now,(Join-Path $TestDirectory 'missing-calendar.txt'),[ref]$reason)
if ($missing -or $reason -ne 'calendar_missing') { throw 'Missing calendar must block' }
'PASS: account isolation, 1.25R target, profit stop, schedule freshness, completeness markers and news boundaries'
