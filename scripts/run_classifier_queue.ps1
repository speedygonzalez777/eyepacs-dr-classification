$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$results = Join-Path $root 'results\classification\transfer_learning'
$logs = Join-Path $root 'runs\classifier-queue'
$statusPath = Join-Path $logs 'status.jsonl'
$env:EYEPACS_DATASET_ROOT = 'F:\ZPB\dataset\original'

$experiments = @(
    @{ Model = 'mobilevit_s';       Preprocessing = 'crop_clahe_resize'; Batch = 20 }
    @{ Model = 'convnext_tiny';     Preprocessing = 'crop_clahe_resize'; Batch = 15 }
    @{ Model = 'convnextv2_pico';   Preprocessing = 'crop_resize';       Batch = 32 }
    @{ Model = 'convnextv2_atto';   Preprocessing = 'crop_resize';       Batch = 32 }
    @{ Model = 'mobilevit_s';       Preprocessing = 'crop_resize';       Batch = 20 }
    @{ Model = 'mobilenetv3_large'; Preprocessing = 'crop_resize';       Batch = 32 }
    @{ Model = 'efficientnetv2_b3'; Preprocessing = 'crop_resize';       Batch = 20 }
    @{ Model = 'convnext_tiny';     Preprocessing = 'crop_resize';       Batch = 15 }
)
$common = @(
    '--dataset', 'clean_dataset', '--preprocessed', '--epochs', '50',
    '--backbone-lr', '1e-5', '--classifier-lr', '1e-4', '--weight-decay', '0.01',
    '--dropout', '0.3', '--early-stopping-patience', '4', '--early-stopping-min-delta', '0.001'
)

function Write-QueueLog($message) {
    Add-Content -LiteralPath (Join-Path $logs 'queue.log') -Encoding UTF8 -Value "$([DateTimeOffset]::Now.ToString('o')) [$PID] $message"
}

function Write-Status($entry) {
    Add-Content -LiteralPath $statusPath -Encoding UTF8 -Value (ConvertTo-Json -InputObject $entry -Compress)
    Write-QueueLog "$($entry.status) $($entry.experiment) $($entry.preprocessing) $($entry.run_id) exit=$($entry.exit_code) seconds=$($entry.duration_seconds)"
}

function Assert-GpuIdle {
    $gpuProcesses = & nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
    if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi could not verify GPU availability.' }
    $pythonProcesses = $gpuProcesses | Where-Object { $_ -match '(?i)python(?:w|\d+)?\.exe' }
    if ($pythonProcesses) { throw "Python still owns GPU resources: $pythonProcesses" }
}

New-Item -ItemType Directory -Force -Path $logs | Out-Null
$lock = [IO.File]::Open((Join-Path $logs 'queue.lock'), 'OpenOrCreate', 'ReadWrite', 'None')
try {
    Write-QueueLog 'Queue started.'
    Set-Location -LiteralPath $root
    Assert-GpuIdle
    $sessionId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
    $preflightOut = Join-Path $logs "$sessionId-preflight.stdout.log"
    $preflightErr = Join-Path $logs "$sessionId-preflight.stderr.log"
    $check = Start-Process -FilePath $python -ArgumentList @('-B', 'scripts/check_classifier_cache.py', '--require-bf16') `
        -WorkingDirectory $root -WindowStyle Hidden -Wait -PassThru `
        -RedirectStandardOutput $preflightOut -RedirectStandardError $preflightErr
    if ($check.ExitCode -ne 0) { throw "Cache or CUDA preflight failed. See $preflightOut and $preflightErr" }
    Write-QueueLog "Cache and CUDA preflight passed. See $preflightOut"

    $latest = @{}
    if (Test-Path -LiteralPath $statusPath) {
        Get-Content -LiteralPath $statusPath | ForEach-Object {
            $record = ConvertFrom-Json $_
            $latest["$($record.experiment)/$($record.preprocessing)"] = $record
        }
    }

    $failed = 0
    for ($index = 0; $index -lt $experiments.Count; $index++) {
        $job = $experiments[$index]
        $experiment = "$($job.Model)_5class"
        if ($job.Model -eq 'convnext_tiny' -and $job.Preprocessing -eq 'crop_resize') {
            $experiment += '_no_clahe'
        }
        $key = "$experiment/$($job.Preprocessing)"
        $prior = $latest[$key]
        if ($prior.status -eq 'completed') {
            Write-QueueLog "Skipping completed $key ($($prior.run_id))."
            continue
        }
        if ($prior.status -eq 'running') {
            if (-not (Select-String -LiteralPath $prior.stdout -Pattern '^Training completed\.$' -Quiet) -or
                -not (Test-Path -LiteralPath (Join-Path $prior.run_dir 'best_model.pt'))) {
                throw "Previous run $($prior.run_id) has no recorded outcome. See $($prior.stdout) and $($prior.stderr)"
            }
            $prior.status = 'completed'
            $prior.exit_code = 0
            $finished = (Get-Item -LiteralPath $prior.stdout).LastWriteTimeUtc
            $prior.ended_at = $finished.ToString('o')
            $prior.duration_seconds = [math]::Round(($finished - [DateTimeOffset]::Parse($prior.started_at).UtcDateTime).TotalSeconds, 1)
            Write-Status $prior
            continue
        }

        Assert-GpuIdle
        $runId = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 8)
        $runDir = Join-Path $results "$($job.Model)\$experiment\$runId"
        if (Test-Path -LiteralPath $runDir) { throw "Run already exists: $runDir" }
        $started = [DateTimeOffset]::Now
        $entry = @{
            position = $index + 1; experiment = $experiment; preprocessing = $job.Preprocessing
            batch_size = $job.Batch; run_id = $runId; run_dir = $runDir
            stdout = Join-Path $logs "$runId.stdout.log"; stderr = Join-Path $logs "$runId.stderr.log"
            status = 'running'; started_at = $started.ToString('o')
            ended_at = $null; duration_seconds = $null; exit_code = $null
        }
        Write-Status $entry
        $arguments = @(
            '-B', '-u', 'scripts/train_transfer_learning.py', '--experiment', $experiment,
            '--preprocessing', $job.Preprocessing, '--batch-size', $job.Batch, '--run-id', $runId
        ) + $common
        # On Windows, Start-Process -Wait waits for the training process and its DataLoader workers.
        $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root `
            -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput $entry.stdout -RedirectStandardError $entry.stderr
        $ended = [DateTimeOffset]::Now
        $entry.exit_code = $process.ExitCode
        $entry.ended_at = $ended.ToString('o')
        $entry.duration_seconds = [math]::Round(($ended - $started).TotalSeconds, 1)
        $entry.status = 'failed'
        if ($process.ExitCode -eq 0 -and (Test-Path -LiteralPath (Join-Path $runDir 'best_model.pt'))) {
            $entry.status = 'completed'
        }
        Write-Status $entry

        if ($entry.status -eq 'failed') {
            $failed++
            Assert-GpuIdle
            $sharedFailure = 'ModuleNotFoundError|requires CUDA with native BF16|CUDA driver|disk full|No space left|Unexpected preprocessed image dimensions|Prepare the EyePACS PNGs first|Filtered roster differs|PermissionError|split checksum|Could not read (?:image|a PNG)'
            if (Select-String -LiteralPath $entry.stderr -Pattern $sharedFailure -Quiet) {
                throw "Shared pipeline failure. See $($entry.stderr)"
            }
        }
    }
    Write-QueueLog "Queue finished. Failed experiments: $failed."
    if ($failed) { exit 1 }
}
catch {
    Write-QueueLog "Queue stopped. $_"
    throw
}
finally {
    $lock.Dispose()
}
