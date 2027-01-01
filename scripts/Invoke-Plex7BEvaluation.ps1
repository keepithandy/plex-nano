#requires -Version 5.1
<#
.SYNOPSIS
    Check the Plex 7B evaluator, score a local comparison, or collect a new one.
.DESCRIPTION
    Run from the Windows checkout. Uses an existing WSL Python environment.
    All supplied model and report paths are absolute Linux paths. No training.
.EXAMPLE
    .\scripts\Invoke-Plex7BEvaluation.ps1
.EXAMPLE
    .\scripts\Invoke-Plex7BEvaluation.ps1 -CheckpointRoot /home/me/run -Suite pilot
.EXAMPLE
    .\scripts\Invoke-Plex7BEvaluation.ps1 -Rescore /home/me/comparison.jsonl
.EXAMPLE
    .\scripts\Invoke-Plex7BEvaluation.ps1 -Experiment002 verify -RunDirectory /home/me/p7-002
#>
[CmdletBinding(DefaultParameterSetName='Check')]
param(
    [Parameter(Mandatory, ParameterSetName='Compare')]
    [string]$CheckpointRoot,
    [Parameter(ParameterSetName='Compare')]
    [ValidateSet('pilot', 'development-001')]
    [string]$Suite = 'development-001',
    [Parameter(ParameterSetName='Compare')]
    [switch]$FileMapProbe,
    [Parameter(Mandatory, ParameterSetName='Score')]
    [string]$Rescore,
    [Parameter(Mandatory, ParameterSetName='Experiment002')]
    [ValidateSet('base', 'stage', 'review', 'verify')]
    [string]$Experiment002,
    [Parameter(Mandatory, ParameterSetName='Experiment002')]
    [string]$RunDirectory,
    [Parameter(ParameterSetName='Experiment002')]
    [string]$Checkpoint,
    [string]$Distro = 'Ubuntu',
    [string]$PythonPath,
    [string]$OutputDirectory
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) { throw 'WSL is unavailable.' }
if ($FileMapProbe -and $Suite -ne 'development-001') { throw 'FileMapProbe requires development-001.' }
$LinuxHome = & wsl.exe -d $Distro --exec /usr/bin/printenv HOME
if ($LASTEXITCODE -ne 0 -or -not $LinuxHome) { throw "Cannot resolve HOME for $Distro." }
$LinuxHome = $LinuxHome.Trim().TrimEnd('/')
if (-not $PythonPath) { $PythonPath = "$LinuxHome/plex-7b/.venv-p7/bin/python" }
if (-not $OutputDirectory) { $OutputDirectory = $LinuxHome }
foreach ($Path in @($PythonPath, $CheckpointRoot, $Rescore, $OutputDirectory, $RunDirectory, $Checkpoint)) {
    if ($Path -and -not $Path.StartsWith('/')) { throw "Expected an absolute WSL path: $Path" }
}

function Invoke-PlexEvaluationPython {
    param([string[]]$PythonArguments)
    & wsl.exe -d $Distro --exec $PythonPath -B @PythonArguments
    if ($LASTEXITCODE -ne 0) { throw "P7 evaluation failed (exit $LASTEXITCODE)." }
}

Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    if ($PSCmdlet.ParameterSetName -eq 'Experiment002') {
        if (($Experiment002 -eq 'stage') -ne [bool]$Checkpoint) {
            throw 'Provide -Checkpoint for experiment 002 stage only.'
        }
        $Arguments002 = @('scripts/plex_p7_eval_002.py', $Experiment002.ToLowerInvariant(), '--run', $RunDirectory)
        if ($Checkpoint) { $Arguments002 += @('--checkpoint', $Checkpoint) }
        Invoke-PlexEvaluationPython $Arguments002
        return
    }
    $OutputStem = $OutputDirectory.TrimEnd('/') + '/plex-p7-' + [guid]::NewGuid().ToString('N')
    if ($PSCmdlet.ParameterSetName -ne 'Score') {
        Invoke-PlexEvaluationPython @('-S', 'scripts/plex_p7_train.py', '--check-data',
            '--dataset', 'training/p7/expanded-001.json')
        Invoke-PlexEvaluationPython @('-m', 'unittest', 'discover', '-s', 'scripts', '-p', 'test_plex_p7_*.py', '-f')
        if ($PSCmdlet.ParameterSetName -eq 'Check') {
            Invoke-PlexEvaluationPython @('-S', 'scripts/plex_p7_prepare_002.py')
            return
        }
        $Rescore = "$OutputStem.jsonl"
        Write-Host "Collecting $Suite responses in $Rescore"
        $CompareArguments = @('scripts/plex_p7_compare.py', '--experiment-001',
            '--checkpoint-root', $CheckpointRoot, '--dataset', "benchmarks/p7/$Suite.json",
            '--output', $Rescore)
        if ($FileMapProbe) { $CompareArguments += '--file-map-probe' }
        Invoke-PlexEvaluationPython $CompareArguments
    }
    Invoke-PlexEvaluationPython @('scripts/plex_p7_report.py', '--input', $Rescore,
        '--output', "$OutputStem.scores.json")
    Write-Host "Saved $OutputStem.scores.json"
}
finally {
    Pop-Location
}
