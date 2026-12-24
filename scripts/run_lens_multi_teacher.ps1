[CmdletBinding()]
param([switch] $Smoke, [switch] $CacheOnly)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$queueLock = $null
try {
    $python = (Resolve-Path -LiteralPath '.\.venv\Scripts\python.exe').Path
    $queue = '.\runs\lens-multi-teacher'
    $options = @()
    if ($Smoke) {
        $queue = Join-Path $queue 'smoke'
        $options += '--smoke'
    }
    $null = New-Item -ItemType Directory -Force -Path $queue
    $queueLock = [System.IO.File]::Open(
        (Join-Path (Resolve-Path -LiteralPath $queue).Path 'queue.lock'),
        [System.IO.FileMode]::OpenOrCreate, [System.IO.FileAccess]::ReadWrite,
        [System.IO.FileShare]::None)
    foreach ($stage in 'cache', 'kd', 'ce', 'report') {
        & $python -B -u -m src.classification.multi_teacher $stage @options
        if ($LASTEXITCODE -ne 0) { throw "Stage $stage failed (exit $LASTEXITCODE)." }
        if ($CacheOnly) { break }
    }
} finally {
    if ($null -ne $queueLock) { $queueLock.Dispose() }
    Pop-Location
}
