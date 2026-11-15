$ErrorActionPreference='Stop'
$repoRoot='D:\Proj\harness-rsi'
$targets=@()
foreach($name in @('newtask_utility_20261115_v1','newtask_utility_20261115_v2','training_numerics_cpu_20261115_v1')) {
    $targets+=@(Get-ChildItem -LiteralPath (Join-Path $repoRoot ('bottleneck_diagnostics\'+$name)) -File | Where-Object {$_.Name -notin @('COMPLETE_DIAGNOSTIC_LOGS.zip','SYNC_RECEIPT.json')})
}
$targets+=@(Get-ChildItem -LiteralPath (Join-Path $repoRoot 'bottleneck_diagnostics\newtask_utility_20261115_v2\archive_parts') -File)
$targets+=@(Get-ChildItem -LiteralPath (Join-Path $repoRoot 'paper\route_update_20261115') -File)
foreach($suffix in @('README.md','RESEARCH_ROUTE.md','notes\adjacent\ADJACENT_SUMMARY.md','notes\adjacent\prompt-opt.md','notes\rl-credit\RL_CREDIT_SUMMARY.md','paper\NEW_TASK_UTILITY_EVIDENCE_20261115.md','discussion_docs\research_plan_20261115_v1\Harness_RSI_Research_Plan_20261115.docx','discussion_docs\research_plan_20261115_v1\_build\build_doc.py')) {
    $targets+=@(Get-Item -LiteralPath (Join-Path $repoRoot $suffix))
}
$metadata=@()
foreach($file in ($targets | Sort-Object FullName -Unique)) {
    $bytes=[IO.File]::ReadAllBytes($file.FullName)
    $rel=$file.FullName.Substring($repoRoot.Length+1).Replace('\','/')
    $header=[Text.Encoding]::ASCII.GetBytes('blob '+$bytes.Length+[char]0)
    $buf=New-Object byte[] ($header.Length+$bytes.Length)
    [Array]::Copy($header,0,$buf,0,$header.Length)
    [Array]::Copy($bytes,0,$buf,$header.Length,$bytes.Length)
    $blob=[Convert]::ToHexString([Security.Cryptography.SHA1]::HashData($buf)).ToLower()
    $small=$bytes.Length -lt 5000 -and $file.Extension -notin @('.zip','.gz','.docx') -and $rel -notlike '*/archive_parts/*'
    $row=[ordered]@{path=$rel;sha=$blob;size=$bytes.Length;small=$small}
    if($small){$row.content=[Text.Encoding]::UTF8.GetString($bytes)}
    $metadata+=@($row)
}
$metadata | ConvertTo-Json -Depth 4 -Compress
