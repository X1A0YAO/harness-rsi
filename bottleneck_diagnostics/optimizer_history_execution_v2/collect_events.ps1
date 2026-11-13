$ErrorActionPreference = 'Stop'
$base = $PSScriptRoot
$owned = Get-Content -Raw -LiteralPath "$base\execution\seed42\owned_worker.json" | ConvertFrom-Json
$start = [DateTimeOffset]::FromUnixTimeMilliseconds([long]($owned.started_unix * 1000)).UtcDateTime
$end = [DateTime]::UtcNow
$records = @()
$status = 'PASS_QUERY'
$queryError = $null
try {
    $events = @(Get-WinEvent -FilterHashtable @{LogName='System';ProviderName='Microsoft-Windows-Resource-Exhaustion-Detector';Id=2004;StartTime=$start;EndTime=$end} -ErrorAction Stop)
    foreach ($event in $events) {
        $records += @{record_id=$event.RecordId;time_utc=$event.TimeCreated.ToUniversalTime().ToString('o');id=$event.Id}
    }
} catch {
    if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') {
        $status = 'QUERY_FAILED'
        $queryError = $_.Exception.Message
    }
}
$data = @{status=$status;start_utc=$start.ToString('o');end_utc=$end.ToString('o');event_count=$records.Count;events=$records;error=$queryError}
$out = "$base\execution\windows_event2004.json"
if (Test-Path -LiteralPath $out) { throw 'Refusing overwrite' }
$data | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $out -Encoding UTF8
$data | ConvertTo-Json -Depth 8
