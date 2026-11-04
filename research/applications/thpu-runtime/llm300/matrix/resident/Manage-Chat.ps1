#requires -Version 5.1
[CmdletBinding()]
param(
    [Parameter(Position=0)][ValidateSet('Install','Start','Status','Open','Stop','Uninstall')][string]$Action='Status',
    [string]$ModelDirectory='E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS-modern',
    [string]$Results='E:\AI-Models\GGUF\LLM\ThPU-Grok-1-results\resident-chat',
    [string]$Runtime='',
    [ValidateRange(1024,65535)][int]$Port=8741
)
$ErrorActionPreference='Stop'
$folder=Join-Path $env:LOCALAPPDATA 'AnharmonicLabs\ThPUChat'
$configPath=Join-Path $folder 'config.json'
$startup=Join-Path ([Environment]::GetFolderPath('Startup')) 'AnharmonicLabs ThPU model.lnk'
$desktop=Join-Path ([Environment]::GetFolderPath('Desktop')) 'ThPU Local Studio.lnk'
$marker='AnharmonicLabs resident ThPU model v1'
$python=Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
$pythonw=Join-Path (Split-Path $python) 'pythonw.exe'
$supervisor=Join-Path $PSScriptRoot 'supervisor.py'
function WslPath([string]$Path){
    $p=& wsl.exe -d Ubuntu --exec wslpath -a -u $Path
    if($LASTEXITCODE -ne 0){throw 'WSL path conversion failed'}
    return $p.Trim()
}
function Check-Link([string]$Path){
    if(Test-Path -LiteralPath $Path){
        $link=(New-Object -ComObject WScript.Shell).CreateShortcut($Path)
        if($link.Description -ne $marker){throw "A different shortcut exists at $Path"}
    }
}
function Get-State {
    try {return Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/status" -TimeoutSec 4} catch {return $null}
}
if($Action -eq 'Install'){
    Check-Link $startup;Check-Link $desktop
    if(-not(Test-Path -LiteralPath $pythonw)){throw 'Python 3.12 installation not found'}
    if(Test-Path -LiteralPath $configPath){
        $old=Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
        $Port=$old.port
        if(Get-State){throw 'Stop the existing model service before reinstalling its configuration'}
    }
    [void][IO.Directory]::CreateDirectory($folder)
    [void][IO.Directory]::CreateDirectory($Results)
    if(-not $Runtime){
        $Runtime=& wsl.exe -d Ubuntu --exec python3 -c "from pathlib import Path; print(Path.home()/'.local/share/thpu-grok314-resident-v2/runtime')"
        if($LASTEXITCODE -ne 0){throw 'WSL runtime lookup failed'}
        $Runtime=$Runtime.Trim()
    }
    $config=@{port=$Port;runtime=$Runtime;model=(WslPath $ModelDirectory);state=(WslPath $Results);
        supervisor_state=(WslPath (Join-Path $folder 'supervisor-status.json'));
        startup_link=$startup;server_linux=(WslPath (Join-Path $PSScriptRoot 'server.py'));config_linux=(WslPath $configPath)}
    [IO.File]::WriteAllText($configPath,($config|ConvertTo-Json),[Text.UTF8Encoding]::new($false))
    $shell=New-Object -ComObject WScript.Shell
    $link=$shell.CreateShortcut($startup);$link.TargetPath=$pythonw
    $link.Arguments='"'+$supervisor+'" --config "'+$configPath+'"';$link.WorkingDirectory=$PSScriptRoot;$link.Description=$marker;$link.Save()
    $link=$shell.CreateShortcut($desktop);$link.TargetPath=Join-Path $PSHOME 'powershell.exe'
    $link.Arguments='-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "'+$PSCommandPath+'" Open'
    $link.WorkingDirectory=$PSScriptRoot;$link.Description=$marker;$link.Save()
    Write-Output 'Installed sign-in startup and ThPU Local Studio desktop shortcut.'
}
if(-not(Test-Path -LiteralPath $configPath)){throw 'Run Install first'}
$config=Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json;$Port=[int]$config.port
if($Action -in 'Stop','Uninstall'){
    if($Action -eq 'Uninstall'){
        foreach($path in @($startup,$desktop)){Check-Link $path;if(Test-Path -LiteralPath $path){Remove-Item -LiteralPath $path}}
    }
    [IO.File]::WriteAllText((Join-Path $folder 'stop'),'stop')
    Write-Output 'Requested stop. Saved prompts and results remain local.';return
}
if($Action -eq 'Status'){
    $state=Get-State
    if($state){$state.PSObject.Properties.Remove('csrf');$state.PSObject.Properties.Remove('job');$state|ConvertTo-Json -Depth 5}
    else{Write-Output 'Local model service is not responding.'}
    return
}
if(-not(Get-State)){
    Start-Process -FilePath $pythonw -ArgumentList ('"'+$supervisor+'" --config "'+$configPath+'"') -WorkingDirectory $PSScriptRoot -WindowStyle Hidden
}
Write-Output "Local studio: http://127.0.0.1:$Port"
if($Action -eq 'Open'){Start-Process "http://127.0.0.1:$Port"}
