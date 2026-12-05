param(
    [ValidateSet('Start', 'Stop', 'Status')]
    [string]$Action = 'Start',
    [switch]$OpenBrowser
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$profilePath = Join-Path $projectRoot 'local/flash-v13-profile.json'
$profile = Get-Content -LiteralPath $profilePath -Raw -Encoding UTF8 | ConvertFrom-Json
$pythonPath = Join-Path $projectRoot $profile.runtime.python
$port = $profile.server.port
$stateDirectory = Join-Path $projectRoot '.tools/web-ui'
$statePath = Join-Path $stateDirectory 'process.json'
$url = 'http://127.0.0.1:' + $port

function Get-OwnedProcess {
    if (-not (Test-Path -LiteralPath $statePath)) { return $null }
    $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $candidate = Get-Process -Id $saved.process_id -ErrorAction SilentlyContinue
    if ($null -eq $candidate) { return $null }
    if ($candidate.Path -ne $saved.executable -or
        $candidate.StartTime.ToUniversalTime() -ne ([datetimeoffset]$saved.started_at).UtcDateTime) {
        throw 'Saved UI process identity does not match. Refusing to control this process.'
    }
    return $candidate
}

$ownedProcess = Get-OwnedProcess
if ($Action -eq 'Stop') {
    if ($null -ne $ownedProcess) {
        # The virtual environment's Python launcher can own the HTTP server as a child.
        & taskkill.exe /PID $ownedProcess.Id /T /F | Out-Null
        if ($LASTEXITCODE -ne 0) { throw 'Could not stop the owned UI process tree.' }
        Write-Output ('Stopped web UI (PID ' + $ownedProcess.Id + ').')
    } else {
        Write-Output 'Web UI is not running.'
    }
    if (Test-Path -LiteralPath $statePath) { Remove-Item -LiteralPath $statePath }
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

if ($null -ne $ownedProcess) {
    Write-Output ('Web UI is ready: ' + $url)
    if ($OpenBrowser) { Start-Process $url }
    exit 0
}
if (-not (Test-Path -LiteralPath $pythonPath) -or
    -not (Test-Path -LiteralPath (Join-Path $projectRoot $profile.model.path))) {
    throw 'Install the Flash v1.3 runtime and checkpoint first. See local/README.md.'
}
if (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue) {
    throw ('Port ' + $port + ' is already occupied.')
}
New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
$arguments = @('-m', 'scripts.flash_web_ui', '--profile', ('"' + $profilePath + '"'))
$startedProcess = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WindowStyle Hidden -PassThru -WorkingDirectory $projectRoot -RedirectStandardOutput (Join-Path $stateDirectory 'stdout.log') -RedirectStandardError (Join-Path $stateDirectory 'stderr.log')
@{
    process_id = $startedProcess.Id
    executable = $startedProcess.Path
    started_at = $startedProcess.StartTime.ToUniversalTime().ToString('o')
} | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8

$clock = [Diagnostics.Stopwatch]::StartNew()
while ($clock.Elapsed.TotalSeconds -lt 90) {
    $startedProcess.Refresh()
    if ($startedProcess.HasExited) {
        Get-Content -LiteralPath (Join-Path $stateDirectory 'stderr.log') -Tail 20
        throw 'Web UI exited during startup.'
    }
    try {
        $status = Invoke-RestMethod -Uri ($url + '/api/status') -TimeoutSec 2
        if ($status.ready -and $status.selected -eq 'flash-v1.3') {
            Write-Output ('Ready: ' + $url)
            if ($OpenBrowser) { Start-Process $url }
            exit 0
        }
    } catch {
        # Wait for Flash to load and the UI to bind its loopback socket.
    }
    Start-Sleep -Milliseconds 300
}
throw 'Web UI startup timed out. Check .tools/web-ui/stderr.log.'
