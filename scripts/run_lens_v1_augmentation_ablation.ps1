param(
    [string]$Python,
    [ValidatePattern('^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$')]
    [string]$RunId,
    [switch]$VerifyOnly
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $Python = Join-Path $root '.venv\Scripts\python.exe'
}
$Python = (Get-Command $Python -CommandType Application -ErrorAction Stop).Source
if (-not $RunId) {
    $RunId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
}
$experiments = @(
    'lens_tiny_5class_aug_ablation_baseline',
    'lens_tiny_5class_aug_ablation_oversampling',
    'lens_tiny_5class_aug_ablation_heavy',
    'lens_tiny_5class_aug_ablation_heavy_oversampling'
)

Push-Location -LiteralPath $root
try {
    $auditArgs = @('-B', 'scripts/verify_lens_v1_augmentation_ablation.py')
    if (-not $VerifyOnly) { $auditArgs += '--require-bf16' }
    & $Python @auditArgs
    if ($LASTEXITCODE -ne 0) { throw 'Ablation preflight failed.' }

    $runDirs = @{}
    foreach ($experiment in $experiments) {
        $arguments = @('-B', 'scripts/train_transfer_learning.py', '--experiment', $experiment, '--run-id', $RunId)
        $resolvedJson = & $Python @arguments --dry-run
        if ($LASTEXITCODE -ne 0) { throw "Could not resolve $experiment." }
        $resolved = ($resolvedJson -join "`n") | ConvertFrom-Json
        $runDirs[$experiment] = $resolved.output_dir
        if (Test-Path -LiteralPath $resolved.output_dir) { throw "Run already exists: $($resolved.output_dir)" }
        Write-Host "$experiment -> $($resolved.output_dir)"
    }
    if ($VerifyOnly) { return }

    foreach ($experiment in $experiments) {
        Write-Host "Starting $experiment ($RunId)"
        & $Python -B -u scripts/train_transfer_learning.py --experiment $experiment --run-id $RunId
        if ($LASTEXITCODE -ne 0) { throw "$experiment failed. Run directory $($runDirs[$experiment])" }
        $history = @(Import-Csv -LiteralPath (Join-Path $runDirs[$experiment] 'history.csv'))
        $config = Get-Content -Raw -LiteralPath (Join-Path $runDirs[$experiment] 'config.json') | ConvertFrom-Json
        if ($history.Count -ne $config.augmentation_ablation.validation_intervals -or
            [int]$history[-1].optimizer_steps -ne $config.augmentation_ablation.optimizer_steps_total -or
            -not (Test-Path -LiteralPath (Join-Path $runDirs[$experiment] 'best_model.pt'))) {
            throw "$experiment did not commit the complete optimizer budget and best checkpoint."
        }
    }
    Write-Host "Completed all four experiments ($RunId)."
}
finally {
    Pop-Location
}
