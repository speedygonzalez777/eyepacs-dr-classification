[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string] $QueueName,
    [switch] $FullSplit,
    [switch] $CheckOnly
)
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$queueLock = $null
try {
    if (-not $QueueName) {
        $QueueName = if ($FullSplit) { 'full-split-seed42' } else { 'paired-seed42' }
    }
    $python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
    $entry = (Resolve-Path -LiteralPath '.\scripts\train_lens_v4_images.py').Path
    $queue = Join-Path '.\runs\lens-v4\image-queues' $QueueName
    $results = '.\results\classification\fine_tuning\lens_v4_tiny'
    if (-not $CheckOnly) {
        $null = New-Item -ItemType Directory -Force -Path $queue
        $queueLock = [System.IO.File]::Open(
            (Join-Path (Resolve-Path -LiteralPath $queue).Path 'queue.lock'),
            [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None)
    }

    if (-not $FullSplit -or $CheckOnly) {
        $checkArgs = @('check')
        if ($FullSplit) { $checkArgs += '--full-split' }
        & $python $entry @checkArgs
        if ($LASTEXITCODE -ne 0) { throw "V4 preflight failed (exit $LASTEXITCODE)." }
    }

    $arms = if ($FullSplit) { 'split_full' } else { 'flat_both', 'split' }
    foreach ($arm in $arms) {
        $marker = Join-Path $queue "$arm.txt"
        if (Test-Path -LiteralPath $marker) {
            $id = (Get-Content -Raw -LiteralPath $marker).Trim()
            if ($id -cnotmatch '^\d{8}T\d{6}Z-[0-9a-f]{8}$') { throw "Invalid run ID in $marker" }
        } else {
            $id = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
            if (-not $CheckOnly) { Set-Content -LiteralPath $marker -Value $id -Encoding Ascii }
        }
        $folder = Join-Path (Join-Path $results "lens_v4_tiny_5class_image_$arm") $id
        if (Test-Path -LiteralPath $folder) {
            $options = @('resume', '--run', $folder)
        } elseif ($FullSplit) {
            $options = @('train', '--variant', 'split', '--full-split', '--run-id', $id, '--seed', '42',
                         '--epochs', '40', '--batch-size', '8', '--accumulation', '4', '--workers', '4')
        } else {
            $options = @('train', '--variant', $arm, '--run-id', $id, '--seed', '42',
                         '--epochs', '60', '--batch-size', '8', '--accumulation', '4', '--workers', '4')
        }
        Write-Host "V4 $arm  $($options -join ' ')"
        if ($CheckOnly) { continue }
        & $python $entry @options
        if ($LASTEXITCODE -ne 0) {
            throw "V4 $arm failed (exit $LASTEXITCODE). Queue stopped. Rerun the same queue to resume."
        }
        $artifacts = @('history.csv','last_checkpoint.pt','best_macro_f1_model.pt','best_unfrozen_macro_f1_model.pt')
        if ($FullSplit) {
            $artifacts += @('best_dr01_ap_model.pt','best_roc_auc_model.pt','best_tuned_f2_model.pt','best_val_ce_model.pt')
        }
        foreach ($artifact in $artifacts) {
            if (-not (Test-Path -LiteralPath (Join-Path $folder $artifact) -PathType Leaf)) {
                throw "V4 $arm is missing $artifact. Queue stopped."
            }
        }
        Write-Host "V4 $arm completed in $folder"
    }
} finally {
    if ($null -ne $queueLock) { $queueLock.Dispose() }
    Pop-Location
}
