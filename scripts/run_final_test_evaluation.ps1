[CmdletBinding()]
param(
    [switch] $AuditOnly,
    [string] $Python,
    [string] $ImagesDir,
    [ValidateRange(0, 4)]
    [int] $Workers = 2,
    [string] $Experiment
)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if (-not $Python) {
        $Python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
    }
    $arguments = @('-B', '-m', 'src.classification.final_test_evaluation', '--workers', $Workers)
    if ($AuditOnly) { $arguments += '--audit-only' }
    if ($ImagesDir) { $arguments += @('--images-dir', $ImagesDir) }
    if ($Experiment) { $arguments += @('--experiment', $Experiment) }
    & $Python @arguments
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
finally {
    Pop-Location
}

