# Pure file/arithmetic validation: no fresh OS inspection or settings writes.
$ErrorActionPreference = 'Stop'
$base = $PSScriptRoot
$initial = Get-Content -LiteralPath "$base\SNAPSHOT.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$current = Get-Content -LiteralPath "$base\SNAPSHOT_CORRECTED.json" -Raw -Encoding UTF8 | ConvertFrom-Json
$errors = @()
foreach ($pair in @(@($initial,'capture_initial.ps1'),@($current,'capture.ps1'))) {
    $s = $pair[0]
    $hash = (Get-FileHash -LiteralPath (Join-Path $base $pair[1]) -Algorithm SHA256).Hash.ToLower()
    if ($s.source_sha256 -ne $hash) { throw 'Snapshot source hash mismatch' }
    $computed = ([double]$s.commit_limit_bytes - [double]$s.committed_bytes)/1GB
    if ([Math]::Abs($computed-$s.headroom_gib) -gt 1e-12) { throw 'Headroom mismatch' }
    if ($s.headroom_gib -ge 12 -or $s.status -ne 'STOP_INSUFFICIENT_HOST_COMMIT_HEADROOM') { throw 'Unexpected captured admission state' }
    foreach ($field in @('system_settings_changed','applications_terminated','gpu_calls','model_loads','training_updates')) {
        if ($s.$field -ne 0) { throw "Nonzero activity: $field" }
    }
}
$expectedGap = [Math]::Max([double]0,[double](12-$current.headroom_gib))
if ([Math]::Abs($expectedGap-$current.gap_to_gate_gib) -gt 1e-12) { throw 'Corrected gap mismatch' }
foreach ($x in @(8.88570785522461,12.0,13.25)) {
    $expected = if ($x -lt 12) { 12-$x } else { 0.0 }
    if ([Math]::Abs([Math]::Max([double]0,[double](12-$x))-$expected) -gt 1e-12) { throw 'Fractional/boundary gap check failed' }
}
$hashes = [ordered]@{}
foreach ($name in @('capture_initial.ps1','capture.ps1','SNAPSHOT.json','SNAPSHOT_CORRECTED.json','REVIEW.md','validate.ps1')) {
    $hashes[$name] = (Get-FileHash -LiteralPath (Join-Path $base $name) -Algorithm SHA256).Hash.ToLower()
}
$result = [ordered]@{
    status='PASS_READ_ONLY_SNAPSHOT_VALIDATION_WITH_INITIAL_DERIVED_FIELD_CORRECTION';
    initial_gap_reported=$initial.gap_to_gate_gib;
    initial_gap_from_raw_counters=12-$initial.headroom_gib;
    initial_limitation='Integer overload rounded the derived gap; raw counters, headroom and stop decision remain valid. Original retained.';
    corrected_gap=$current.gap_to_gate_gib;
    unchanged_gate_status=$true;
    source_and_snapshot_hashes=$hashes;
    validates_os_change=$false;
    performed_os_change=$false
}
$json = $result | ConvertTo-Json -Depth 5
$stream = [System.IO.File]::Open("$base\VALIDATION.json",[System.IO.FileMode]::CreateNew,[System.IO.FileAccess]::Write)
try {
    $bytes = [System.Text.UTF8Encoding]::new($false).GetBytes($json + [Environment]::NewLine)
    $stream.Write($bytes,0,$bytes.Length)
} finally { $stream.Dispose() }
$json
