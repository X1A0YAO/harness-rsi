$ErrorActionPreference='Stop'
$repo='D:\Proj\harness-rsi'
function Record($file){
 $raw=[IO.File]::ReadAllBytes($file.FullName);$h=[Text.Encoding]::ASCII.GetBytes(('blob '+$raw.Length+[char]0));$buf=New-Object byte[] ($h.Length+$raw.Length)
 [Array]::Copy($h,0,$buf,0,$h.Length);[Array]::Copy($raw,0,$buf,$h.Length,$raw.Length)
 [pscustomobject]@{path=$file.FullName.Substring($repo.Length+1).Replace('\','/');bytes=$raw.Length;sha=([BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash($buf))).Replace('-','').ToLower();sha256=([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($raw))).Replace('-','').ToLower()}
}
$records=@(Get-ChildItem -LiteralPath $PSScriptRoot -File | Where-Object Name -notin @('server.before.mjs','PUBLICATION_MANIFEST.json','SYNC_RECEIPT.json') | Sort-Object Name | ForEach-Object {Record $_})
$p=Join-Path $PSScriptRoot 'PUBLICATION_MANIFEST.json'
[ordered]@{scope='Offline response contract repair and test evidence; no credentials; old server backup retained locally';files=$records}|ConvertTo-Json -Depth 10|Set-Content -LiteralPath $p -Encoding utf8
$records+=Record (Get-Item -LiteralPath $p)
$records|ConvertTo-Json -Compress
