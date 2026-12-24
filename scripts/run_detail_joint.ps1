[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string] $QueueName = 'paired-seed42',
    [switch] $Scratch,
    [switch] $DR01,
    [switch] $Smoke,
    [switch] $CheckOnly
)
$ErrorActionPreference = 'Stop'
if ($DR01 -and -not $Scratch) { throw '-DR01 requires -Scratch.' }
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$queueLock = $null
try {
    $python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
    $entry = (Resolve-Path -LiteralPath '.\scripts\train_detail_joint.py').Path
    $base = '.\runs\lens_detail_joint'
    $queues = if ($Smoke) { 'smoke_queues' } else { 'queues' }
    $suffix = if ($DR01) { '_scratch_dr01' } elseif ($Scratch) { '_scratch' } else { '' }
    $queues += $suffix
    $queue = Join-Path (Join-Path $base $queues) $QueueName
    $pair = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8)
    if (-not $CheckOnly) {
        $null = New-Item -ItemType Directory -Force -Path $queue
        $queueLock = [System.IO.File]::Open(
            (Join-Path (Resolve-Path -LiteralPath $queue).Path 'queue.lock'),
            [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite,
            [System.IO.FileShare]::None)
        $marker = Join-Path $queue 'pair.txt'
        if (Test-Path -LiteralPath $marker) {
            $pair = (Get-Content -Raw -LiteralPath $marker).Trim()
            if ($pair -cnotmatch '^\d{8}T\d{6}Z-[0-9a-f]{8}$') { throw 'Invalid pair ID' }
        } else {
            Set-Content -LiteralPath $marker -Value $pair -Encoding Ascii
        }
    }
    $options = @('--pair', $pair)
    if ($Smoke) { $options += '--smoke' }
    if ($Scratch) { $options += '--scratch' }
    if ($DR01) { $options += '--dr01' }
    $results = if ($Smoke) { Join-Path $base 'smoke' }
        elseif ($DR01) { '.\results\classification\from_scratch\lens_detail' }
        else { '.\results\classification\fine_tuning\lens_detail' }
    $grades = if ($DR01) { 'dr01' } else { '5class' }
    $summary = if ($Smoke) { 'smoke_comparison' } else { 'comparison' }
    $summary += $suffix
    foreach ($stage in @('check', 'classification', 'multitask', 'compare')) {
        & $python $entry $stage @options
        if ($LASTEXITCODE -ne 0) {
            throw "Detail $stage failed (exit $LASTEXITCODE). Queue stopped. Repeat the command to resume."
        }
        if ($CheckOnly) { break }
        if ($stage -eq 'check') { continue }
        if ($stage -eq 'compare') {
            $folder = Join-Path (Join-Path $base $summary) $pair
            $files = @('comparison.json', 'metrics.csv')
            if ($Scratch) { $files += 'matched_epochs.csv' }
        } else {
            $experiment = "lens_detail_$($grades)_$($stage)_1024"
            if ($Scratch) { $experiment = "$($experiment)_scratch" }
            $folder = Join-Path (Join-Path $results $experiment) $pair
            $files = @('history.csv', 'last_checkpoint.pt', 'best_dr01_ap_model.pt',
                       'detail_classifier.pt', 'validation_predictions.csv')
        }
        foreach ($file in $files) {
            if (-not (Test-Path -LiteralPath (Join-Path $folder $file) -PathType Leaf)) {
                throw "Missing $file in $folder. Queue stopped."
            }
        }
        Write-Host "Detail $stage completed in $folder"
    }
} finally {
    if ($null -ne $queueLock) { $queueLock.Dispose() }
    Pop-Location
}
