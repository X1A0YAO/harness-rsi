param([string]$Repository = 'X1A0YAO/harness-rsi')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$prefix = 'harness-rsi-survey/'
$tmp = Join-Path $PSScriptRoot '.sync-tmp'
New-Item -ItemType Directory -Path $tmp -Force | Out-Null
function Api($endpoint, $method = 'GET', $body = $null) {
    if ($null -eq $body) { $raw = & gh api $endpoint }
    else {
        $bodyFile = Join-Path $tmp 'request.json'
        [IO.File]::WriteAllText($bodyFile, ($body | ConvertTo-Json -Depth 20), [Text.UTF8Encoding]::new($false))
        $raw = & gh api $endpoint --method $method --input $bodyFile
    }
    if ($LASTEXITCODE -ne 0) { throw "GitHub API failed: $method $endpoint" }
    return ($raw | ConvertFrom-Json)
}
$repo = Api "repos/$Repository"
$branch = $repo.default_branch
$headRef = Api "repos/$Repository/git/ref/heads/$branch"
$parent = $headRef.object.sha
$commit = Api "repos/$Repository/git/commits/$parent"
$files = [System.Collections.Generic.List[System.IO.FileInfo]]::new()
foreach ($name in @('.gitignore','CODEX_FIRST_ROUND_HARNESS_RSI.md','harness_rsi_4060_smoke.py')) {
    $files.Add((Get-Item -LiteralPath (Join-Path $root $name)))
}
foreach ($file in (Get-ChildItem -LiteralPath $PSScriptRoot -File -Recurse)) {
    if ($file.FullName.StartsWith($tmp, [StringComparison]::OrdinalIgnoreCase)) { continue }
    if ($file.Name -eq 'SYNC_RECEIPT.json') { continue }
    if ($file.Extension -in @('.md','.txt','.json','.jsonl','.log','.py','.ps1','.sh','.patch')) { $files.Add($file) }
}
foreach ($runName in @('round1_20261112_a','round1_20261112_b')) {
 $runs = Join-Path $root "runs\$runName"
 if (Test-Path -LiteralPath $runs) {
    foreach ($file in (Get-ChildItem -LiteralPath $runs -File -Recurse)) {
        if ($file.FullName -match '[\\/]adapter[\\/]') { continue }
        if ($file.Extension -in @('.json','.jsonl')) { $files.Add($file) }
    }
 }
}
$entries = @()
$hashes = @{}
$blobHashes = @{}
foreach ($file in ($files | Sort-Object FullName -Unique)) {
    $relative = [IO.Path]::GetRelativePath($root, $file.FullName).Replace('\','/')
    $bytes = [IO.File]::ReadAllBytes($file.FullName)
    $content = [Text.Encoding]::UTF8.GetString($bytes)
    if ($content -match '(hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{25,}|X-Amz-Signature=[a-fA-F0-9]{40,}|Authorization:\s*Bearer\s+[A-Za-z0-9])') {
        throw "Potential credential in artifact; not uploading: $relative"
    }
    $entries += @{path=($prefix + $relative); mode='100644'; type='blob'; content=$content}
    $hashes[$relative] = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    $header = [Text.Encoding]::ASCII.GetBytes("blob $($bytes.Length)" + [char]0)
    [byte[]]$blobBytes = $header + $bytes
    $blobHashes[$relative] = [BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash($blobBytes)).Replace('-','').ToLowerInvariant()
}
$tree = Api "repos/$Repository/git/trees" 'POST' @{base_tree=$commit.tree.sha; tree=$entries}
$remoteTree = Api "repos/$Repository/git/trees/$($tree.sha)?recursive=1"
$remoteBlobs = @{}
foreach ($item in $remoteTree.tree) { $remoteBlobs[$item.path] = $item.sha }
foreach ($relative in $blobHashes.Keys) {
    if ($remoteBlobs[$prefix + $relative] -ne $blobHashes[$relative]) { throw "Remote byte verification failed: $relative" }
}
$newCommit = Api "repos/$Repository/git/commits" 'POST' @{message='Record Harness-RSI round-1 local pilot, reproducibility checks and measured results'; tree=$tree.sha; parents=@($parent)}
$updated = Api "repos/$Repository/git/refs/heads/$branch" 'PATCH' @{sha=$newCommit.sha; force=$false}
$verified = Api "repos/$Repository/git/ref/heads/$branch"
if ($verified.object.sha -ne $newCommit.sha) { throw 'Remote branch verification failed' }
$receipt = @{repository=$Repository; branch=$branch; parent=$parent; commit=$newCommit.sha; tree=$tree.sha; timestamp=(Get-Date -Format o); files=$hashes; verified_git_blob_sha1=$blobHashes; adapter_weights_uploaded=$false}
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $PSScriptRoot 'SYNC_RECEIPT.json') -Encoding utf8
Write-Output "Verified GitHub commit: https://github.com/$Repository/commit/$($newCommit.sha)"
Write-Output "Synced $($entries.Count) text artifacts; adapters and model/cache/virtualenv files excluded."
