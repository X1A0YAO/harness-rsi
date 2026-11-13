param([double]$MinimumHeadroomGiB = 12)
# Read-only admission check. Does not launch anything or change Windows settings.
$ErrorActionPreference = 'Stop'
if ($MinimumHeadroomGiB -le 0) { throw 'Headroom threshold must be positive' }
$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
if ($null -eq $m.CommittedBytes -or $null -eq $m.CommitLimit -or $m.CommitLimit -le 0) {
    @{status='UNKNOWN_NO_GPU_ADMISSION';reason='Missing Windows commit counters'} | ConvertTo-Json
    exit 3
}
$headroom = [double]$m.CommitLimit - [double]$m.CommittedBytes
$pass = $headroom -ge ($MinimumHeadroomGiB * 1GB)
$status = if ($pass) { 'HEADROOM_GATE_PASS_NOT_CAPACITY_PROOF' } else { 'STOP_INSUFFICIENT_HOST_COMMIT_HEADROOM' }
@{observed_utc=[DateTime]::UtcNow.ToString('o');status=$status;committed_bytes=$m.CommittedBytes;
  commit_limit_bytes=$m.CommitLimit;headroom_gib=$headroom/1GB;minimum_headroom_gib=$MinimumHeadroomGiB;
  available_physical_mib=$m.AvailableMBytes;changes_performed=0;
  note='Conservative engineering admission threshold,not a learned requirement or guarantee of model success.'} | ConvertTo-Json
if (-not $pass) { exit 2 }
