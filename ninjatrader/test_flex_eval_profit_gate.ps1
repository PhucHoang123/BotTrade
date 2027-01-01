$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'FlexEvalProfitGate.cs'
Add-Type -Path $source
$policy = [BotTrade.FlexEvaluation.ProfitGate]
function Check-Gate($profit, [bool]$identity, [bool]$reconciled, [bool]$paused, [bool]$expected, [bool]$expectedPause, [string]$expectedReason) {
    $pauseNow = $false
    $reason = ''
    $actual = $policy::CanSubmitEntry($profit, $identity, $reconciled, $paused, [ref]$pauseNow, [ref]$reason)
    if ($actual -ne $expected -or $pauseNow -ne $expectedPause -or $reason -ne $expectedReason) {
        throw "Profit gate mismatch: $actual / $pauseNow / $reason"
    }
}
Check-Gate ([decimal]1249.99) $true $true $false $true $false 'clear'
Check-Gate ([decimal]1250) $true $true $false $false $true 'profit_target_paused'
Check-Gate ([decimal]1300) $true $true $false $false $true 'profit_target_paused'
Check-Gate ([decimal]100) $true $true $true $false $true 'profit_target_paused'
Check-Gate ([decimal]0) $false $true $false $false $false 'account_not_verified'
Check-Gate ([decimal]0) $true $false $false $false $false 'realized_profit_unavailable'
Check-Gate $null $true $true $false $false $false 'realized_profit_unavailable'
Write-Output 'PASS: $1,250 threshold, sticky pause, account identity and accounting gates'
