param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$outputDir = Join-Path $repoRoot "outputs\qac_finetune"
$logPath = Join-Path $outputDir "qac_finetune.log"
$exitPath = Join-Path $outputDir "qac_finetune_exit_code.txt"

New-Item -ItemType Directory -Path $outputDir -Force | Out-Null
Push-Location $repoRoot
try {
    & $Python -u "scripts/models/qac_finetune.py" 2>&1 | Tee-Object -FilePath $logPath
    $trainingExitCode = $LASTEXITCODE
    Set-Content -LiteralPath $exitPath -Value $trainingExitCode
    exit $trainingExitCode
}
finally {
    Pop-Location
}
