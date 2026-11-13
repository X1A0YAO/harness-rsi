param([switch]$ConfirmedIdle)
$ErrorActionPreference = 'Stop'
if (-not $ConfirmedIdle) { throw 'Requires explicit confirmation that main-thread training, plots and reports have finished.' }
$workspace = [IO.Path]::GetFullPath('D:\Proj')
$old = [IO.Path]::GetFullPath('D:\Proj\harness-rsi-survey')
$new = [IO.Path]::GetFullPath('D:\Proj\harness-rsi')
if ((Resolve-Path -LiteralPath $old).ProviderPath -ne $old) { throw 'Unexpected resolved project path' }
if (-not $old.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase) -or -not $new.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Target outside intended workspace' }
if (Test-Path -LiteralPath $new) { throw 'Destination already exists; refusing to overwrite it' }
if (Test-Path -LiteralPath (Join-Path $old '.git')) { throw 'Nested repository requires separate review; refusing to merge metadata' }
if (Test-Path -LiteralPath (Join-Path $workspace '.git\index.lock')) { throw 'Git index is locked' }
$allRuns = Get-Content -LiteralPath (Join-Path $old 'round2_ppo_kl_pilot\all_runs_manifest.json') -Raw | ConvertFrom-Json
if (@($allRuns).Count -ne 20 -or @($allRuns | Where-Object { $_.kind -eq 'main' }).Count -ne 18) { throw 'Pilot is not complete' }
if (@($allRuns | Where-Object { $_.status -ne 'PASS' }).Count -ne 0) { throw 'A recorded arm failed' }
if (-not (Test-Path -LiteralPath (Join-Path $old 'round2_ppo_kl_pilot\COMPARISON.md'))) { throw 'Final report missing' }
$preservation = Get-Content -LiteralPath (Join-Path $old 'round2_ppo_kl_pilot\preservation_after.json') -Raw | ConvertFrom-Json
if (-not $preservation.unchanged) { throw 'Original experiment integrity failed' }
$audit = Get-Content -LiteralPath (Join-Path $old 'round2_ppo_kl_pilot\side_verification_20261113\audit_final.json') -Raw | ConvertFrom-Json
if ($audit.status -ne 'PASS' -or $audit.completed_runs -ne 20) { throw 'Final independent verification missing' }
$known = @('_remote-snapshot','.git','sim','sim_results','sync','.gitignore','BUDGET_AND_SURFACE.md','harness_rsi_4060_smoke.py','OBJECTIONS.md','prereg_sim.md','README.md','REVIEW_RESPONSE.md','THEORY_APPENDIX.md')
$unexpected = @(Get-ChildItem -LiteralPath $workspace -Force | Where-Object { $_.Name -notin ($known + @('harness-rsi-survey','weight-space-rsi')) })
if ($unexpected.Count) { throw "Unclassified root items; nothing moved: $($unexpected.Name -join ', ')" }
$relativeAudit = [IO.Path]::GetRelativePath($old, $PSScriptRoot)
$newAudit = Join-Path $new $relativeAudit
$headBefore = (& git --no-optional-locks -C $workspace rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Harness Git HEAD' }
$indexBefore = (Get-FileHash -LiteralPath (Join-Path $workspace '.git\index') -Algorithm SHA256).Hash
$stagedBefore = (& git --no-optional-locks -C $workspace diff --cached --name-status | Out-String)
$worktreeSetting = (& git --no-optional-locks -C $workspace config --local --get core.worktree | Out-String).Trim()
if ($worktreeSetting) { throw 'Explicit core.worktree needs separate path handling; nothing moved' }
$plan = @()
foreach ($name in $known) {
    $source = Join-Path $workspace $name
    if (-not (Test-Path -LiteralPath $source)) { continue }
    $relative = switch ($name) {
        '.gitignore' { 'legacy_root\.gitignore' }
        'README.md' { 'legacy_root\README_PHASE0.md' }
        'harness_rsi_4060_smoke.py' { 'legacy_root\harness_rsi_4060_smoke.original.py' }
        '_remote-snapshot' { 'legacy_root\_remote-snapshot' }
        default { $name }
    }
    if (Test-Path -LiteralPath (Join-Path $old $relative)) { throw "Destination collision: $relative" }
    $target = [IO.Path]::GetFullPath((Join-Path $new $relative))
    if (-not $target.StartsWith($new + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid computed target' }
    $resolvedSource = (Resolve-Path -LiteralPath $source).ProviderPath
    if (-not $resolvedSource.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Invalid source outside workspace' }
    $plan += [pscustomobject]@{source=$resolvedSource;target=$target;relative=$relative}
}
$manifest = [ordered]@{timestamp=(Get-Date -Format o); old_project=$old; new_project=$new; plan=$plan; completed=@(); environment_path_repairs=@(); git_HEAD_before=$headBefore; git_index_before=$indexBefore; weight_space_moved=$false; remote_push=$false}
$pendingFile = Join-Path $PSScriptRoot 'MIGRATION_PENDING.json'
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $pendingFile -Encoding utf8
Move-Item -LiteralPath $old -Destination $new
foreach ($item in $plan) {
    $parent = Split-Path $item.target
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent | Out-Null }
    Move-Item -LiteralPath $item.source -Destination $item.target -Force
    $manifest.completed += $item
    $manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $newAudit 'MIGRATION_PENDING.json') -Encoding utf8
}
# Repair only generated virtualenv launchers/activation paths, not experimental code or logs.
$utf8 = [Text.UTF8Encoding]::new($false, $true)
foreach ($relativeEnv in @('.venv-round1','round2_ppo_kl_pilot\.venv-plots')) {
    $envDir = Join-Path $new $relativeEnv
    if (-not (Test-Path -LiteralPath $envDir)) { continue }
    $candidates = @(Get-ChildItem -LiteralPath (Join-Path $envDir 'bin') -File -Force)
    if (Test-Path -LiteralPath (Join-Path $envDir 'pyvenv.cfg')) { $candidates += Get-Item -LiteralPath (Join-Path $envDir 'pyvenv.cfg') }
    foreach ($file in $candidates) {
        if (($file.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $file.Length -gt 262144) { continue }
        try { $text = $utf8.GetString([IO.File]::ReadAllBytes($file.FullName)) } catch { continue }
        if ($text.IndexOf([char]0) -ge 0) { continue }
        $updated = $text.Replace('/mnt/d/Proj/harness-rsi-survey','/mnt/d/Proj/harness-rsi').Replace($old,$new)
        if ($updated -eq $text) { continue }
        $before = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
        [IO.File]::WriteAllBytes($file.FullName, $utf8.GetBytes($updated))
        $manifest.environment_path_repairs += [pscustomobject]@{file=[IO.Path]::GetRelativePath($new,$file.FullName);before_sha256=$before;after_sha256=(Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash}
    }
}
$headAfter = (& git --no-optional-locks -C $new rev-parse HEAD).Trim()
$stagedAfter = (& git --no-optional-locks -C $new diff --cached --name-status | Out-String)
$repoRoot = (& git --no-optional-locks -C $new rev-parse --show-toplevel).Trim().Replace('/','\')
if ($headBefore -ne $headAfter -or $stagedBefore -ne $stagedAfter -or $repoRoot -ne $new) { throw 'Git history/index semantic verification failed; do not reset or overwrite metadata' }
$manifest['git_HEAD_after'] = $headAfter
$manifest['git_index_after'] = (Get-FileHash -LiteralPath (Join-Path $new '.git\index') -Algorithm SHA256).Hash
$manifest['git_staging_preserved'] = $true
$rootItems = @(Get-ChildItem -LiteralPath $workspace -Force)
if ($rootItems.Count -ne 2 -or @($rootItems | Where-Object { -not $_.PSIsContainer -or $_.Name -notin @('harness-rsi','weight-space-rsi') }).Count) { throw 'Root layout differs from the requested two-project structure' }
$manifest['root_items_after'] = @($rootItems.Name)
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $newAudit 'MIGRATION.json') -Encoding utf8
Write-Output "Moved Harness project to $new"
Write-Output "D:\Proj now contains only: $($rootItems.Name -join ', ')"
Write-Output "Git HEAD and staged contents preserved; no commit, reset, or remote push."
