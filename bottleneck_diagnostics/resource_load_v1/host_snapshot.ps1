# Minimal read-only runtime telemetry. No system changes or process operations.
$ErrorActionPreference = 'Stop'
$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory -OperationTimeoutSec 5
if ($null -eq $m.CommittedBytes -or $null -eq $m.CommitLimit) { throw 'Missing commit counters' }
[ordered]@{observed_utc=[DateTime]::UtcNow.ToString('o');committed_bytes=$m.CommittedBytes;
    commit_limit_bytes=$m.CommitLimit;available_physical_mib=$m.AvailableMBytes} | ConvertTo-Json -Compress
