param([switch]$Apply,[string]$ExpectedSha256='')
# Approved scope only: C system-managed, D fixed 16384 MiB. Never restarts.
$ErrorActionPreference='Stop'
$base=$PSScriptRoot
$key='HKLM:\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management'
function Write-NewJson([string]$Name,$Value) {
    $json=$Value | ConvertTo-Json -Depth 8
    $stream=[IO.File]::Open((Join-Path $base $Name),[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
    try { $bytes=[Text.UTF8Encoding]::new($false).GetBytes($json); $stream.Write($bytes,0,$bytes.Length) } finally { $stream.Dispose() }
}
function Read-Configuration {
    [ordered]@{
        observed_utc=[DateTime]::UtcNow.ToString('o');
        automatic=[bool](Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile;
        registry=@((Get-ItemProperty -LiteralPath $key -Name PagingFiles).PagingFiles);
        settings=@(Get-CimInstance Win32_PageFileSetting | Select-Object Name,InitialSize,MaximumSize);
        runtime=@(Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,CurrentUsage,PeakUsage);
        boot_utc=(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToUniversalTime().ToString('o')
    }
}
$desired=@(@{Name='C:\pagefile.sys';InitialSize=0;MaximumSize=0},@{Name='D:\pagefile.sys';InitialSize=16384;MaximumSize=16384})
if (-not $Apply) {
    @{mode='DRY_RUN_NO_OS_WRITES';desired=$desired;automatic_all_drives=$false;restart=$false;model_loads=0;training_updates=0} | ConvertTo-Json -Depth 4
    exit 0
}
$actual=(Get-FileHash -LiteralPath $PSCommandPath -Algorithm SHA256).Hash.ToLower()
if (-not $ExpectedSha256 -or $actual -ne $ExpectedSha256) { throw 'Reviewed script hash mismatch' }
$admin=([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) { throw 'Administrator confirmation required; no changes performed' }
Write-NewJson 'STARTED.json' @{pid=$PID;time_utc=[DateTime]::UtcNow.ToString('o');source_sha256=$actual;admin=$admin;restart_authorized=$false}
$before=$null
$mutated=$false
try {
    $before=Read-Configuration
    Write-NewJson 'ADMIN_BEFORE.json' $before
    if (-not $before.automatic -or $before.registry.Count -ne 1 -or $before.registry[0] -ne '?:\pagefile.sys') { throw 'Initial automatic-pagefile configuration changed; stop before write' }
    if ($before.settings.Count -ne 0) { throw 'Unexpected explicit pagefile settings; stop before write' }
    if (@($before.runtime | Where-Object { $_.Name -ne 'C:\pagefile.sys' }).Count -gt 0) { throw 'Unexpected runtime pagefile on another drive' }
    $disk=Get-CimInstance Win32_LogicalDisk -Filter "DeviceID='D:'"
    if ($disk.DriveType -ne 3 -or $disk.FreeSpace -lt 32GB) { throw 'D drive unavailable or less than 32 GiB free' }
    $system=Get-WmiObject -Class Win32_ComputerSystem -EnableAllPrivileges
    $mutated=$true
    $system.AutomaticManagedPagefile=$false
    $null=$system.Put()
    # PageFileSetting's documented backing value: one REG_MULTI_SZ update avoids
    # class-instance create/update conflicts while preserving C system management.
    Set-ItemProperty -LiteralPath $key -Name PagingFiles -Value ([string[]]@('C:\pagefile.sys 0 0','D:\pagefile.sys 16384 16384'))
    $after=Read-Configuration
    Write-NewJson 'ADMIN_AFTER.json' $after
    if ($after.automatic -or $after.settings.Count -ne 2) { throw 'Unexpected resulting pagefile configuration' }
    if (Compare-Object @($after.registry) @('C:\pagefile.sys 0 0','D:\pagefile.sys 16384 16384')) { throw 'Registry read-back differs from approved values' }
    foreach($wanted in $desired) {
        $found=@($after.settings | Where-Object {$_.Name -eq $wanted.Name})
        if ($found.Count -ne 1 -or $found[0].InitialSize -ne $wanted.InitialSize -or $found[0].MaximumSize -ne $wanted.MaximumSize) { throw 'Read-back differs from approved values' }
    }
    if ($after.boot_utc -ne $before.boot_utc) { throw 'Boot identity unexpectedly changed' }
    Write-NewJson 'RESULT.json' @{status='PASS_CONFIGURED_NO_RESTART';source_sha256=$actual;desired=$desired;
        runtime_after=$after.runtime;boot_utc=$after.boot_utc;restarts=0;model_loads=0;training_updates=0;
        note='Configuration read-back passed. Runtime activation is separate and may require user-managed restart.'}
    exit 0
} catch {
    $message=$_.Exception.ToString()
    $rollback='NOT_NEEDED_NO_WRITE'
    if($mutated -and $null -ne $before) {
        try {
            $system=Get-WmiObject -Class Win32_ComputerSystem -EnableAllPrivileges
            $system.AutomaticManagedPagefile=[bool]$before.automatic
            $null=$system.Put()
            Set-ItemProperty -LiteralPath $key -Name PagingFiles -Value ([string[]]$before.registry)
            $restored=Read-Configuration
            Write-NewJson 'ROLLBACK.json' $restored
            if ($restored.automatic -ne $before.automatic -or (Compare-Object @($restored.registry) @($before.registry))) { throw 'Rollback configuration did not match backup' }
            $rollback='ORIGINAL_CONFIGURATION_RESTORED_NO_RESTART'
        } catch { $rollback='ROLLBACK_NOT_CONFIRMED: '+$_.Exception.Message }
    }
    Write-NewJson 'RESULT.json' @{status='STOP_CONFIGURATION_ERROR';error=$message;rollback=$rollback;restarts=0;model_loads=0;training_updates=0}
    exit 1
}
