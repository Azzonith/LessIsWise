param(
    [ValidateSet('Start', 'Stop', 'Status')]
    [string]$Action = 'Start',
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$modelsPath = Join-Path $projectRoot 'local/ui-models.json'
$stateDirectory = Join-Path $projectRoot '.tools/web-ui'
$statePath = Join-Path $stateDirectory 'process.json'
$url = 'http://127.0.0.1:8088'

function Get-OwnedProcess {
    if (-not (Test-Path -LiteralPath $statePath)) { return $null }
    $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $candidate = Get-Process -Id $saved.process_id -ErrorAction SilentlyContinue
    if ($null -eq $candidate) { return $null }
    if ($candidate.Path -ne $saved.executable -or
        $candidate.StartTime.ToUniversalTime().ToString('o') -ne $saved.started_at) {
        throw 'Saved UI process identity does not match. Refusing to control this process.'
    }
    return $candidate
}

$ownedProcess = Get-OwnedProcess
if ($Action -eq 'Stop') {
    if ($null -ne $ownedProcess) {
        Stop-Process -Id $ownedProcess.Id
        Write-Output ('Stopped web UI (PID ' + $ownedProcess.Id + ').')
    } else {
        Write-Output 'Web UI is not running.'
    }
    exit 0
}
if ($Action -eq 'Status') {
    if ($null -ne $ownedProcess) {
        Write-Output ('Web UI PID ' + $ownedProcess.Id + ': ' + $url)
    } else {
        Write-Output 'Web UI is not running.'
    }
    exit 0
}

if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'The project Python environment is missing. Follow README.md setup first.'
}
$registry = Get-Content -LiteralPath $modelsPath -Raw | ConvertFrom-Json
foreach ($entry in $registry.models) {
    $modelProfilePath = Join-Path (Split-Path -Parent $modelsPath) $entry.profile
    $modelProfile = Get-Content -LiteralPath $modelProfilePath -Raw | ConvertFrom-Json
    if (-not (Test-Path -LiteralPath (Join-Path $projectRoot $modelProfile.model.path))) {
        Write-Output ('Not installed: ' + $entry.label + '. See local/README.md to install it.')
        continue
    }
    $launcher = if ($modelProfile.server.backend -eq 'native-slots-v1') { 'native-server.ps1' } else { 'local-server.ps1' }
    & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot $launcher) -ProfilePath $modelProfilePath
    if ($LASTEXITCODE -ne 0) { throw ('The local model could not start: ' + $entry.label) }
}

if ($null -ne $ownedProcess) {
    Write-Output ('Web UI is ready: ' + $url)
    if ($OpenBrowser) { Start-Process $url }
    exit 0
}
$listener = Get-NetTCPConnection -LocalPort 8088 -State Listen -ErrorAction SilentlyContinue
if ($null -ne $listener) { throw 'Port 8088 is already occupied.' }
New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
$arguments = @('-m', 'lesswise', 'web', '--models', ('"' + $modelsPath + '"'))
$startedProcess = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WindowStyle Hidden -PassThru -WorkingDirectory $projectRoot -RedirectStandardOutput (Join-Path $stateDirectory 'stdout.log') -RedirectStandardError (Join-Path $stateDirectory 'stderr.log')
@{
    process_id = $startedProcess.Id
    executable = $startedProcess.Path
    started_at = $startedProcess.StartTime.ToUniversalTime().ToString('o')
} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

for ($attempt = 0; $attempt -lt 30; $attempt++) {
    $startedProcess.Refresh()
    if ($startedProcess.HasExited) {
        Get-Content -LiteralPath (Join-Path $stateDirectory 'stderr.log') -Tail 20
        throw 'Web UI exited during startup.'
    }
    try {
        $response = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
        if ($response.StatusCode -eq 200) {
            Write-Output ('Ready: ' + $url)
            if ($OpenBrowser) { Start-Process $url }
            exit 0
        }
    } catch {
        # Wait for the Python HTTP server to bind its loopback socket.
    }
    Start-Sleep -Milliseconds 300
}
throw 'Web UI startup timed out. Check .tools/web-ui/stderr.log.'
