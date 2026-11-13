$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$out = Join-Path $PSScriptRoot 'failure_bottleneck_v1_seed42_20261113'
if (Test-Path -LiteralPath $out) { throw 'Refusing to overwrite failure evidence' }
New-Item -ItemType Directory -Path $out | Out-Null
$utf8 = New-Object System.Text.UTF8Encoding($false)
function Save-Text($name, $value) {
    [IO.File]::WriteAllText((Join-Path $out $name), ($value -join "`n") + "`n", $utf8)
}
Save-Text 'dmesg.txt' (& wsl -e dmesg --ctime 2>&1)
Save-Text 'memory_after.txt' (& wsl -e free -h 2>&1)
Save-Text 'disk_after.txt' (& wsl -e df -h /dev/shm /mnt/d 2>&1)
Save-Text 'gpu_after.txt' (& nvidia-smi 2>&1)
$processes = & wsl -e pgrep -af harness_rsi_bottleneck
$processCode = $LASTEXITCODE
Save-Text 'process_check.json' (@{ checked_utc = [DateTime]::UtcNow.ToString('o'); command = 'wsl -e pgrep -af harness_rsi_bottleneck'; exit_code = $processCode; output = @($processes) } | ConvertTo-Json -Depth 5)
$blobdir = Join-Path $project '.cache-round1/huggingface/hub/models--Qwen--Qwen3-1.7B/blobs'
$shards = @('169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5', '912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9')
$checked = @(foreach ($shard in $shards) {
    $path = Join-Path $blobdir $shard
    $actual = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()
    @{ blob_name = $shard; sha256 = $actual; matches_content_address = ($actual -eq $shard); bytes = (Get-Item -LiteralPath $path).Length }
})
Save-Text 'cached_shard_hashes.json' ($checked | ConvertTo-Json -Depth 5)
Save-Text 'capture_metadata.json' (@{ captured_utc = [DateTime]::UtcNow.ToString('o'); only_post_failure_resources = $true; new_model_loads = 0; optimizer_updates = 0; note = 'Resource snapshots are after termination, not peak measurements. Cached shard hashes use Windows sequential reads; no GPU or mmap retry.' } | ConvertTo-Json)
Write-Output ($checked | ConvertTo-Json -Depth 5)
