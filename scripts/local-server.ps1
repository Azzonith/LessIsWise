param(
    [ValidateSet('Start', 'Stop', 'Status')]
    [string]$Action = 'Start',
    [string]$ProfilePath = 'local/qa-reader-profile.json'
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$resolvedProfile = if ([IO.Path]::IsPathRooted($ProfilePath)) { $ProfilePath } else { Join-Path $projectRoot $ProfilePath }
$profile = Get-Content -LiteralPath $resolvedProfile -Raw | ConvertFrom-Json
$executable = [IO.Path]::GetFullPath((Join-Path $projectRoot ($profile.runtime.directory + '/llama-server.exe')))
$modelPath = [IO.Path]::GetFullPath((Join-Path $projectRoot $profile.model.path))
$stateName = if ($profile.server.port -eq 8087) { 'local-server' } else { 'local-server-' + $profile.server.port }
$stateDirectory = Join-Path $projectRoot ('.tools/' + $stateName)
$statePath = Join-Path $stateDirectory 'process.json'
$stdoutPath = Join-Path $stateDirectory 'stdout.log'
$stderrPath = Join-Path $stateDirectory 'stderr.log'
$endpoint = 'http://127.0.0.1:' + $profile.server.port

function Get-OwnedProcess {
    if (-not (Test-Path -LiteralPath $statePath)) { return $null }
    $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $candidate = Get-Process -Id $saved.process_id -ErrorAction SilentlyContinue
    if ($null -eq $candidate) { return $null }
    if ($candidate.Path -ne $executable -or
        $candidate.StartTime.ToUniversalTime().ToString('o') -ne $saved.started_at) {
        throw 'Saved process identity does not match. Refusing to control this process.'
    }
    if ($saved.model_path -and $saved.model_path -ne $modelPath) {
        throw 'The saved process uses a different model. Choose its original profile to control it.'
    }
    return $candidate
}

$ownedProcess = Get-OwnedProcess
if ($Action -eq 'Stop') {
    if ($null -ne $ownedProcess) {
        Stop-Process -Id $ownedProcess.Id
        Write-Output ('Stopped local model server (PID ' + $ownedProcess.Id + ').')
    } else {
        Write-Output 'Local model server is not running.'
    }
    exit 0
}

if ($Action -eq 'Status') {
    if ($null -eq $ownedProcess) {
        Write-Output 'Local model server is not running.'
    } else {
        Write-Output ('Local model server PID ' + $ownedProcess.Id + ': ' + $endpoint + '/completion')
        Invoke-RestMethod -Uri ($endpoint + '/health') -TimeoutSec 3 | ConvertTo-Json -Compress
    }
    exit 0
}

if ($null -ne $ownedProcess) {
    Write-Output ('Local model server is already running: ' + $endpoint + '/completion')
    exit 0
}
if (-not (Test-Path -LiteralPath $executable) -or -not (Test-Path -LiteralPath $modelPath)) {
    throw ('Install first: .\.venv\Scripts\python.exe scripts/install_local.py --profile "' + $resolvedProfile + '"')
}
if ($profile.server.host -ne '127.0.0.1') {
    throw 'This development launcher only binds to 127.0.0.1.'
}
$listener = Get-NetTCPConnection -LocalPort $profile.server.port -State Listen -ErrorAction SilentlyContinue
if ($null -ne $listener) {
    throw ('Port ' + $profile.server.port + ' is occupied. No existing process was changed.')
}

New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
$arguments = @(
    '--model', ('"' + $modelPath + '"'),
    '--alias', $profile.server.alias,
    '--host', '127.0.0.1', '--port', $profile.server.port,
    '--device', 'Vulkan0', '--n-gpu-layers', '99',
    '--ctx-size', $profile.server.context_size, '--parallel', '1',
    '--offline', '--no-webui', '--log-verbosity', '4'
)
if ($profile.server.api_key) {
    $arguments += @('--api-key', $profile.server.api_key)
}
$startedProcess = Start-Process -FilePath $executable -ArgumentList $arguments -PassThru -WindowStyle Hidden -WorkingDirectory $projectRoot -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
@{
    process_id = $startedProcess.Id
    started_at = $startedProcess.StartTime.ToUniversalTime().ToString('o')
    model_path = $modelPath
} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

for ($attempt = 0; $attempt -lt 60; $attempt++) {
    $startedProcess.Refresh()
    if ($startedProcess.HasExited) {
        Get-Content -LiteralPath $stderrPath -Tail 30
        throw 'Model server exited during startup.'
    }
    try {
        $health = Invoke-RestMethod -Uri ($endpoint + '/health') -TimeoutSec 1
        if ($health.status -eq 'ok') {
            Write-Output ('Ready: ' + $endpoint + '/completion (PID ' + $startedProcess.Id + ')')
            exit 0
        }
    } catch {
        # Loading models return 503 until ready.
    }
    Start-Sleep -Milliseconds 500
}
throw ('Server is still starting. Inspect ' + $stderrPath + ' and run this script with -Action Status.')
