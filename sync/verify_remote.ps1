# sync/verify_remote.ps1 — verify the gh-api tarball sync landed intact
# Usage: powershell -File sync/verify_remote.ps1
$ErrorActionPreference = 'Stop'
$repo = 'X1A0YAO/harness-rsi'
Write-Host "== remote HEAD commit =="
gh api "repos/$repo/commits/master" --jq '.sha[0..6]' 2>$null
if (-not $?) { Write-Host 'NO COMMITS ON REMOTE'; exit 1 }
Write-Host "`n== remote root listing =="
gh api "repos/$repo/contents" --jq '.[].name'
Write-Host "`n== local HEAD =="
git -C (Split-Path $PSScriptRoot -Parent) log --oneline -1
Write-Host "`nDone. Compare remote file list against local (git ls-files)."
