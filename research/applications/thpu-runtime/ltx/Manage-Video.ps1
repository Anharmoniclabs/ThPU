#requires -Version 5.1
[CmdletBinding()]
param([Parameter(Position=0)][ValidateSet('Install','Start','Status','Stop','Open','Uninstall')][string]$Action='Status',
    [string]$ModelDirectory='E:\AI-Models\LTX\ThPU-LTX-2.3-22B',
    [string]$Results='E:\AI-Models\LTX\ThPU-LTX-results',
    [string]$Runtime='',[ValidateRange(1024,65535)][int]$Port=8742)
$ErrorActionPreference='Stop'
$folder=Join-Path $env:LOCALAPPDATA 'AnharmonicLabs\ThPUVideo'
$configPath=Join-Path $folder 'config.json'
$startup=Join-Path ([Environment]::GetFolderPath('Startup')) 'AnharmonicLabs ThPU video.lnk'
$desktop=Join-Path ([Environment]::GetFolderPath('Desktop')) 'ThPU Video Studio.lnk'
$pythonw=Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\pythonw.exe'
$marker='AnharmonicLabs ThPU video v1'
function WslPath([string]$Path){$p=& wsl.exe -d Ubuntu --exec wslpath -a -u $Path;if($LASTEXITCODE -ne 0){throw 'WSL path conversion failed'};return $p.Trim()}
function State {try{return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/status" -TimeoutSec 4}catch{return $null}}
function CheckLink([string]$Path){if(Test-Path -LiteralPath $Path){$l=(New-Object -ComObject WScript.Shell).CreateShortcut($Path);if($l.Description -ne $marker){throw "Another application owns $Path"}}}
if($Action -eq 'Install'){
    CheckLink $startup;CheckLink $desktop
    if(State){throw 'Stop the existing video service before reinstalling'}
    if(-not(Test-Path -LiteralPath $pythonw)){throw 'Python 3.12 is required'}
    [void][IO.Directory]::CreateDirectory($folder);[void][IO.Directory]::CreateDirectory($Results)
    if(-not $Runtime){$Runtime='/home/anharoniclabs/.local/share/thpu-ltx-v1/installed/bin'}
    $config=@{port=$Port;runtime=$Runtime;model=(WslPath $ModelDirectory);state=(WslPath $Results);startup_link=$startup;
        supervisor_state=(WslPath (Join-Path $folder 'supervisor-status.json'));server_linux=(WslPath (Join-Path $PSScriptRoot 'server.py'));config_linux=(WslPath $configPath)}
    [IO.File]::WriteAllText($configPath,($config|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
    $shell=New-Object -ComObject WScript.Shell
    $link=$shell.CreateShortcut($startup);$link.TargetPath=$pythonw;$link.Arguments='"'+(Join-Path $PSScriptRoot 'supervisor.py')+'" --config "'+$configPath+'"';$link.WorkingDirectory=$PSScriptRoot;$link.Description=$marker;$link.Save()
    $link=$shell.CreateShortcut($desktop);$link.TargetPath=Join-Path $PSHOME 'powershell.exe';$link.Arguments='-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "'+$PSCommandPath+'" Open';$link.WorkingDirectory=$PSScriptRoot;$link.Description=$marker;$link.Save()
}
if(-not(Test-Path -LiteralPath $configPath)){throw 'Run Install first'}
$config=Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json;$Port=[int]$config.port
if($Action -in 'Stop','Uninstall'){
    if($Action -eq 'Uninstall'){foreach($path in @($startup,$desktop)){CheckLink $path;if(Test-Path -LiteralPath $path){Remove-Item -LiteralPath $path}}}
    [IO.File]::WriteAllText((Join-Path $folder 'stop'),'stop');'Video stop requested; saved clips retained.';return
}
if($Action -eq 'Status'){$s=State;if($s){$s.PSObject.Properties.Remove('csrf');$s.PSObject.Properties.Remove('jobs');$s|ConvertTo-Json}else{'Video service is not responding.'};return}
if(-not(State)){Start-Process -FilePath $pythonw -ArgumentList ('"'+(Join-Path $PSScriptRoot 'supervisor.py')+'" --config "'+$configPath+'"') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden}
"ThPU Video Studio: http://127.0.0.1:$Port"
if($Action -eq 'Open'){Start-Process "http://127.0.0.1:$Port"}
