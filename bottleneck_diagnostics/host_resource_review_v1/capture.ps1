param([string]$OutputPath = '')
# Read-only host inspection. The only optional write is a new JSON evidence file.
$ErrorActionPreference = 'Stop'
$m = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
$c = Get-CimInstance Win32_ComputerSystem
$o = Get-CimInstance Win32_OperatingSystem
if ($null -eq $m.CommittedBytes -or $null -eq $m.CommitLimit -or $m.CommitLimit -le 0) {
    throw 'Missing commit counters; no admission decision possible'
}
$headroom = ([double]$m.CommitLimit - [double]$m.CommittedBytes) / 1GB
$usage = @(Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,CurrentUsage,PeakUsage)
$settings = @(Get-CimInstance Win32_PageFileSetting | Select-Object Name,InitialSize,MaximumSize)
$paging = @((Get-ItemProperty -LiteralPath 'HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management' -Name PagingFiles).PagingFiles)
$disks = @(Get-CimInstance Win32_LogicalDisk -Filter 'DriveType=3' | Where-Object { $_.DeviceID -in @('C:','D:') } | Select-Object DeviceID,Size,FreeSpace)
$status = if ($headroom -ge 12) { 'HEADROOM_GATE_PASS_NOT_CAPACITY_PROOF' } else { 'STOP_INSUFFICIENT_HOST_COMMIT_HEADROOM' }
$result = [ordered]@{
    observed_utc=[DateTime]::UtcNow.ToString('o'); status=$status;
    windows_caption=$o.Caption; windows_version=$o.Version;
    last_boot_utc=$o.LastBootUpTime.ToUniversalTime().ToString('o');
    total_physical_bytes=$c.TotalPhysicalMemory;
    committed_bytes=$m.CommittedBytes; commit_limit_bytes=$m.CommitLimit;
    headroom_gib=$headroom; minimum_headroom_gib=12;
    gap_to_gate_gib=[Math]::Max([double]0, [double](12-$headroom));
    available_physical_mib=$m.AvailableMBytes;
    nonpaged_pool_bytes=$m.PoolNonpagedBytes; paged_pool_bytes=$m.PoolPagedBytes;
    automatic_managed_pagefile=$c.AutomaticManagedPagefile;
    paging_files_registry=$paging; pagefile_usage=$usage; pagefile_settings=$settings;
    disks=$disks;
    is_administrator=([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator);
    source_sha256=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLower();
    system_settings_changed=0; applications_terminated=0; gpu_calls=0;
    model_loads=0; training_updates=0;
    note='Read-only snapshot. Pagefile configuration differs from runtime allocation. No automatic launch follows a passing gate.'
}
$json = $result | ConvertTo-Json -Depth 6
if ($OutputPath) {
    $absolute = [System.IO.Path]::GetFullPath($OutputPath)
    $stream = [System.IO.File]::Open($absolute, [System.IO.FileMode]::CreateNew, [System.IO.FileAccess]::Write)
    try {
        $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($json + [Environment]::NewLine)
        $stream.Write($bytes,0,$bytes.Length)
    } finally { $stream.Dispose() }
}
$json
