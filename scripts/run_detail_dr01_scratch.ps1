[CmdletBinding()]
param(
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9_-]*$')]
    [string] $QueueName = 'paired-seed42',
    [switch] $Smoke,
    [switch] $CheckOnly
)

$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'run_detail_joint.ps1') -Scratch -DR01 @PSBoundParameters
