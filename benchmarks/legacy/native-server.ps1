param(
    [ValidateSet('Start', 'Stop', 'Status')][string]$Action = 'Start',
    [string]$ProfilePath = 'benchmarks/legacy/decider-4b-shared-profile.json'
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$profileFile = if ([IO.Path]::IsPathRooted($ProfilePath)) { $ProfilePath } else { Join-Path $projectRoot $ProfilePath }
$profile = Get-Content -LiteralPath $profileFile -Raw | ConvertFrom-Json
if ($profile.server.backend -ne 'native-slots-v1' -or $profile.runtime.version -ne 'b11669') {
    throw 'The native worker requires its pinned native-slots-v1 profile.'
}
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$stateDirectory = Join-Path $projectRoot ('.tools/native-server-' + $profile.server.port)
$statePath = Join-Path $stateDirectory 'process.json'
$endpoint = 'http://127.0.0.1:' + $profile.server.port
$ownedProcess = $null
if (Test-Path -LiteralPath $statePath) {
    $saved = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
    $candidate = Get-Process -Id $saved.process_id -ErrorAction SilentlyContinue
    if ($candidate) {
        if ($candidate.Path -ne $saved.executable -or
            $candidate.StartTime.ToUniversalTime().ToString('o') -ne $saved.started_at -or
            $saved.profile -ne [IO.Path]::GetFullPath($profileFile)) {
            throw 'Saved native process identity does not match. No process was changed.'
        }
        $ownedProcess = $candidate
    }
}
if ($Action -eq 'Stop') {
    if ($ownedProcess) { Stop-Process -Id $ownedProcess.Id; Write-Output 'Stopped native slot worker.' }
    else { Write-Output 'Native slot worker is not running.' }
    exit 0
}
if ($Action -eq 'Status') {
    if ($ownedProcess) { Write-Output ('Native slot worker PID ' + $ownedProcess.Id + ': ' + $endpoint) }
    else { Write-Output 'Native slot worker is not running.' }
    exit 0
}
if ($ownedProcess) { Write-Output ('Native slot worker is already running: ' + $endpoint); exit 0 }
if (Get-NetTCPConnection -LocalPort $profile.server.port -State Listen -ErrorAction SilentlyContinue) {
    throw 'The native port is occupied. No existing process was changed.'
}
New-Item -ItemType Directory -Path $stateDirectory -Force | Out-Null
$arguments = @('-m', 'benchmarks.legacy.native_server', '--profile', ('"' + $profileFile + '"'))
$process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WindowStyle Hidden -PassThru -WorkingDirectory $projectRoot -RedirectStandardOutput (Join-Path $stateDirectory 'stdout.log') -RedirectStandardError (Join-Path $stateDirectory 'stderr.log')
@{ process_id = $process.Id; executable = $process.Path
   started_at = $process.StartTime.ToUniversalTime().ToString('o')
   profile = [IO.Path]::GetFullPath($profileFile) } | ConvertTo-Json | Set-Content -LiteralPath $statePath -Encoding UTF8
for ($attempt = 0; $attempt -lt 100; $attempt++) {
    $process.Refresh()
    if ($process.HasExited) {
        Get-Content -LiteralPath (Join-Path $stateDirectory 'stderr.log') -Tail 10
        throw 'Native slot worker exited during startup.'
    }
    try {
        $health = Invoke-RestMethod -Uri ($endpoint + '/health') -TimeoutSec 1
        if ($health.status -eq 'ok') { Write-Output ('Ready: ' + $endpoint + '/score'); exit 0 }
    } catch { }
    Start-Sleep -Milliseconds 300
}
throw 'Native slot worker startup timed out. Check its local logs.'
