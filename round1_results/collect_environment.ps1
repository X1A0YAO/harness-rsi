$ErrorActionPreference = 'Stop'
$resultDir = $PSScriptRoot
$logPath = Join-Path $resultDir 'environment_checks.log'
if (Test-Path -LiteralPath $logPath) { throw 'Refusing to overwrite existing diagnostic log.' }
$records = [System.Collections.Generic.List[object]]::new()
function Record-Native($label, $executable, $arguments) {
    $output = & $executable @arguments 2>&1 | Out-String
    $exitCode = $LASTEXITCODE
    $records.Add([pscustomobject]@{command=$label; exit_code=$exitCode; output=$output.Replace([string][char]0, '')})
    Add-Content -LiteralPath $logPath -Encoding utf8 -Value ("COMMAND: $label`nEXIT: $exitCode`n" + $output.Replace([string][char]0, ''))
}
Record-Native 'nvidia-smi' 'nvidia-smi' @()
Record-Native 'nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv' 'nvidia-smi' @('--query-gpu=name,memory.total,memory.free,driver_version','--format=csv')
Record-Native 'python --version' 'python' @('--version')
Record-Native 'wsl --list --verbose' 'wsl' @('--list','--verbose')
$packageProbe = 'import sys,json,importlib.metadata as m; names=["torch","transformers","peft","accelerate","bitsandbytes"]; v={}; exec("for n in names:\n try: v[n]=m.version(n)\n except m.PackageNotFoundError: v[n]=None"); print(json.dumps({"python":sys.version,"executable":sys.executable,"packages":v},indent=2))'
Record-Native 'python -c <selected-package metadata probe; see collect_environment.ps1>' 'python' @('-c',$packageProbe)
$os = Get-CimInstance Win32_OperatingSystem | Select-Object Caption,Version,OSArchitecture
$disk = Get-PSDrive -PSProvider FileSystem | Select-Object Name,Used,Free
$commands = Get-Command python,python3,py,nvcc,wsl,gh,uv,conda -ErrorAction SilentlyContinue | Select-Object Name,Source
$missing = -not (Test-Path -LiteralPath (Join-Path (Split-Path $resultDir) 'harness_rsi_4060_smoke.py') -PathType Leaf)
$environment = [ordered]@{timestamp=(Get-Date -Format o); os=$os; disks=$disk; executables=$commands; script_missing=$missing; native_checks=$records; wsl_runtime_inspected=$false; packages_installed=$false; model_downloaded=$false; training_started=$false}
$environment | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $resultDir 'environment.json') -Encoding utf8
$environment | ConvertTo-Json -Depth 8
