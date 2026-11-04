#requires -Version 5.1
<#
.SYNOPSIS
Manage the current Windows user's ThPU graphics and audio dispatcher.
.EXAMPLE
.\Manage-ThPU.ps1 Install -Runtime 'C:\ThPU\release'
.EXAMPLE
.\Manage-ThPU.ps1 Render -Scene 'D:\Scenes\lab.blend'
.EXAMPLE
.\Manage-ThPU.ps1 ToeplitzFilter -InputPath 'D:\Clips\robot.mp4' -Threads 1
.NOTES
Keep this checkout and the extracted runtime in stable locations. Install
registers a sign-in shortcut. Uninstall requests a graceful stop and keeps
evidence and queued work. Call Status to see the current worker and jobs.
#>
[CmdletBinding()]
param(
    [Parameter(Position=0)]
    [ValidateSet('Install','Start','Status','Stop','Uninstall','Render','Viewport','Selftest','ToeplitzFilter')]
    [string] $Action = 'Status',
    [string] $Runtime,
    [string] $Blender,
    [string] $Python,
    [string] $Scene,
    [string] $JobId,
    [string] $InputPath,
    [string] $FilterPath,
    [ValidateRange(64,65536)][int] $BlockSamples = 4096,
    [ValidateRange(1,4)][int] $Threads = 1
)
$ErrorActionPreference = 'Stop'
if ($env:OS -ne 'Windows_NT') { throw 'Run this manager on Windows.' }
if ($Scene -and $Action -notin 'Render','Viewport') { throw '-Scene applies to Render or Viewport.' }
if ($JobId -and $Action -ne 'Status') { throw '-JobId applies to Status.' }
if (($Runtime -or $Blender) -and $Action -ne 'Install') { throw '-Runtime and -Blender apply to Install.' }
if (($InputPath -or $FilterPath -or $PSBoundParameters.ContainsKey('BlockSamples') -or $PSBoundParameters.ContainsKey('Threads')) -and $Action -ne 'ToeplitzFilter') { throw 'Audio parameters apply to ToeplitzFilter.' }

$servicePath = (Get-Item -LiteralPath (Join-Path $PSScriptRoot 'thpu_service.py') -ErrorAction Stop).FullName
$startupDirectory = [Environment]::GetFolderPath([Environment+SpecialFolder]::Startup)
if (-not $startupDirectory) { throw 'Could not find the current user Startup folder.' }
$linkPath = Join-Path $startupDirectory 'AnharmonicLabs ThPU graphics dispatcher.lnk'
$marker = 'AnharmonicLabs ThPU user-session graphics dispatcher v1'
$serveArguments = '"' + $servicePath + '" serve'

function Get-OwnedShortcut {
    if (-not (Test-Path -LiteralPath $linkPath)) { return }
    $existing = (New-Object -ComObject WScript.Shell).CreateShortcut($linkPath)
    if ($existing.Description -ne $marker -or $existing.Arguments -notmatch '^"[^"]+\\thpu_service\.py" serve$' -or
        [IO.Path]::GetFileName($existing.TargetPath) -ine 'pythonw.exe') {
        throw "Another shortcut occupies $linkPath. Move or rename it before managing ThPU."
    }
    return $existing
}

function Get-PythonExecutable {
    param($Shortcut)
    if ($Python) { return (Get-Item -LiteralPath $Python -ErrorAction Stop).FullName }
    if ($Shortcut) {
        $oldPython = Join-Path ([IO.Path]::GetDirectoryName($Shortcut.TargetPath)) 'python.exe'
        if (Test-Path -LiteralPath $oldPython -PathType Leaf) { return $oldPython }
    }
    $localPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (Test-Path -LiteralPath $localPython -PathType Leaf) { return $localPython }
    $command = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Path -notlike '*\Microsoft\WindowsApps\*' } | Select-Object -First 1
    if ($command) { return $command.Path }
    throw 'Pass -Python with the full path to your Python 3 interpreter (python.exe).'
}

function Invoke-Dispatcher {
    param([string[]] $Arguments)
    & $pythonPath $servicePath @Arguments
    if ($LASTEXITCODE -ne 0) { throw "ThPU dispatcher returned exit code $LASTEXITCODE." }
}

$owned = Get-OwnedShortcut
if ($Action -eq 'Uninstall' -and $owned) {
    Remove-Item -LiteralPath $linkPath
    Write-Output 'ThPU sign-in startup removed.'
}
if ($Action -eq 'Uninstall') {
    $verifierPath = Join-Path $startupDirectory 'AnharmonicLabs ThPU next sign-in verification.lnk'
    if (Test-Path -LiteralPath $verifierPath) {
        $verifier = (New-Object -ComObject WScript.Shell).CreateShortcut($verifierPath)
        if ($verifier.Description -eq 'AnharmonicLabs ThPU next-sign-in verifier v1' -and
            $verifier.Arguments -match '^"[^"]+\\verify_signin\.py" --check$') {
            Remove-Item -LiteralPath $verifierPath
        }
    }
}
$pythonPath = Get-PythonExecutable $owned
switch ($Action) {
    'Install' {
        if (-not $Runtime) { throw 'Pass -Runtime with the extracted release directory containing thpu.py.' }
        $runtimePath = (Get-Item -LiteralPath $Runtime -ErrorAction Stop).FullName
        if (-not $Blender) { $Blender = Join-Path $env:ProgramFiles 'Blender Foundation\Blender 5.2\blender.exe' }
        $blenderPath = (Get-Item -LiteralPath $Blender -ErrorAction Stop).FullName
        $pythonw = (Get-Item -LiteralPath (Join-Path ([IO.Path]::GetDirectoryName($pythonPath)) 'pythonw.exe')).FullName
        if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '..\blender\session.py') -PathType Leaf)) {
            throw 'Keep the windows and blender folders from this checkout together.'
        }
        Invoke-Dispatcher -Arguments @('configure','--runtime',$runtimePath,'--blender',$blenderPath)
        [void][IO.Directory]::CreateDirectory($startupDirectory)
        $temporary = Join-Path $startupDirectory (([guid]::NewGuid()).ToString() + '.lnk')
        try {
            $link = (New-Object -ComObject WScript.Shell).CreateShortcut($temporary)
            $link.TargetPath = $pythonw
            $link.Arguments = $serveArguments
            $link.WorkingDirectory = $PSScriptRoot
            $link.Description = $marker
            $link.Save()
            if ($owned) { [IO.File]::Replace($temporary, $linkPath, [System.Management.Automation.Language.NullString]::Value) }
            else { [IO.File]::Move($temporary, $linkPath) }
        } finally {
            if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
        }
        Write-Output "Registered per-user sign-in startup: $linkPath"
    }
    'Stop'      { Invoke-Dispatcher -Arguments @('stop'); return }
    'Uninstall' { Invoke-Dispatcher -Arguments @('stop'); return }
    'Status' {
        $arguments = @('status')
        if ($JobId) { $arguments += @('--job',$JobId) }
        Invoke-Dispatcher -Arguments $arguments
        return
    }
    'ToeplitzFilter' {
        if (-not $InputPath) { throw 'Pass -InputPath with an audio file or video containing audio.' }
        $arguments = @('toeplitz-filter','--input',(Get-Item -LiteralPath $InputPath -ErrorAction Stop).FullName,'--block-samples',[string]$BlockSamples,'--threads',[string]$Threads)
        if ($FilterPath) { $arguments += @('--filter',(Get-Item -LiteralPath $FilterPath -ErrorAction Stop).FullName) }
        Invoke-Dispatcher -Arguments $arguments
        return
    }
    { $_ -in 'Render','Viewport','Selftest' } {
        $arguments = @($Action.ToLowerInvariant())
        if ($Scene) { $arguments += @('--scene',(Get-Item -LiteralPath $Scene -ErrorAction Stop).FullName) }
        Invoke-Dispatcher -Arguments $arguments
        return
    }
}
# Install and Start both enter here. A second process yields to the worker lock.
$pythonw = (Get-Item -LiteralPath (Join-Path ([IO.Path]::GetDirectoryName($pythonPath)) 'pythonw.exe')).FullName
Start-Process -FilePath $pythonw -ArgumentList $serveArguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
for ($attempt = 0; $attempt -lt 12; $attempt++) {
    Start-Sleep -Milliseconds 350
    $statusText = & $pythonPath $servicePath status
    if ($LASTEXITCODE -ne 0) { continue }
    $status = ($statusText -join [Environment]::NewLine) | ConvertFrom-Json
    if ($status.worker.state -eq 'running') {
        Write-Output "Dispatcher is running (PID $($status.worker.pid))."
        return
    }
    if ($status.worker.state -eq 'draining') {
        throw 'The existing dispatcher is draining. Close its viewport and wait for active jobs before Start.'
    }
}
throw 'Dispatcher did not become ready. Run Status and inspect its state, then run thpu_service.py serve in a terminal for diagnostics.'
