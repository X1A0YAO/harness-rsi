$ErrorActionPreference='Stop'
$bundle=$PSScriptRoot
$repo='D:\Proj\harness-rsi'
function Get-Record($file) {
    $raw=[IO.File]::ReadAllBytes($file.FullName)
    $header=[Text.Encoding]::ASCII.GetBytes(('blob '+$raw.Length+[char]0))
    $buffer=New-Object byte[] ($header.Length+$raw.Length)
    [Array]::Copy($header,0,$buffer,0,$header.Length)
    [Array]::Copy($raw,0,$buffer,$header.Length,$raw.Length)
    [pscustomobject]@{
        path=$file.FullName.Substring($repo.Length+1).Replace('\','/')
        bytes=$raw.Length
        sha=([BitConverter]::ToString([Security.Cryptography.SHA1]::Create().ComputeHash($buffer))).Replace('-','').ToLower()
        sha256=([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($raw))).Replace('-','').ToLower()
    }
}
$records=@(Get-ChildItem -LiteralPath $bundle -File | Where-Object Name -notin @('PUBLICATION_MANIFEST.json','SYNC_RECEIPT.json') | Sort-Object Name | ForEach-Object {Get-Record $_})
$records | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $bundle 'PUBLICATION_MANIFEST.json') -Encoding utf8
$records+=Get-Record (Get-Item -LiteralPath (Join-Path $bundle 'PUBLICATION_MANIFEST.json'))
$records | ConvertTo-Json -Compress
