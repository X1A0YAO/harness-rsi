$ErrorActionPreference='Stop'
$repo='D:\Proj\harness-rsi'
$folders=@('glm_executor_probe_20261117_v1','glm_executor_probe_20261117_v2','glm_executor_probe_20261117_v3')
function Record($file){
    $raw=[IO.File]::ReadAllBytes($file.FullName)
    $header=[Text.Encoding]::ASCII.GetBytes(('blob '+$raw.Length+[char]0))
    $buf=New-Object byte[] ($header.Length+$raw.Length)
    [Array]::Copy($header,0,$buf,0,$header.Length);[Array]::Copy($raw,0,$buf,$header.Length,$raw.Length)
    [pscustomobject]@{path=$file.FullName.Substring($repo.Length+1).Replace('\','/');bytes=$raw.Length;sha=([BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash($buf))).Replace('-','').ToLower();sha256=([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($raw))).Replace('-','').ToLower()}
}
$records=@()
foreach($name in $folders){
    $folder=Join-Path $repo ('bottleneck_diagnostics/'+$name)
    foreach($f in (Get-ChildItem -LiteralPath $folder -File | Sort-Object Name)){
        if($f.Name -in @('server.before.mjs','PUBLICATION_MANIFEST.json','SYNC_RECEIPT.json')){continue}
        if($f.Extension -notin @('.json','.jsonl','.py','.mjs','.md','.log','.txt','.ps1')){continue}
        $records+=Record $f
    }
}
$manifest=Join-Path $PSScriptRoot 'PUBLICATION_MANIFEST.json'
[ordered]@{scope='Three GLM batches; only code and nonsecret experiment records, no credential files';excluded_local_backup='v2/server.before.mjs retained locally, not published';files=$records} | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $manifest -Encoding utf8
$records+=Record (Get-Item -LiteralPath $manifest)
$records | ConvertTo-Json -Compress
