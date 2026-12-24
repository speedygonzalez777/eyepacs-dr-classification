param(
    [ValidateSet('All', 'V1', 'V2', 'Detail')]
    [string]$Model = 'All',
    [switch]$VerifyOnly,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $Python = Join-Path $root '.venv\Scripts\python.exe'
}
$Python = (Get-Command $Python -CommandType Application -ErrorAction Stop).Source
$experiments = [ordered]@{
    V2 = 'lens_v2_tiny_dr2plus'
    Detail = 'lens_detail_1024_dr2plus'
    V1 = 'lens_v1_tiny_dr2plus'
}
$selected = if ($Model -eq 'All') { $experiments.Values } else { @($experiments[$Model]) }

Push-Location -LiteralPath $root
try {
    foreach ($experiment in $selected) {
        $arguments = @('-B', '-u', '-m', 'src.classification.train_lens_dr2plus', '--experiment', $experiment)
        if ($VerifyOnly) { $arguments += '--verify-only' }
        & $Python @arguments
        if ($LASTEXITCODE -ne 0) { throw "$experiment exited with code $LASTEXITCODE." }
    }
}
finally {
    Pop-Location
}
