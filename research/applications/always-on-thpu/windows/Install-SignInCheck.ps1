# Run from the normal user's desktop after installing the dispatcher.
[CmdletBinding()]
param([string] $Python=(Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'))
$ErrorActionPreference='Stop'
$scriptPath=Join-Path $PSScriptRoot 'verify_signin.py'
$startup=[Environment]::GetFolderPath([Environment+SpecialFolder]::Startup)
$linkPath=Join-Path $startup 'AnharmonicLabs ThPU next sign-in verification.lnk'
$marker='AnharmonicLabs ThPU next-sign-in verifier v1'
$shell=New-Object -ComObject WScript.Shell
if (Test-Path -LiteralPath $linkPath) {
    $old=$shell.CreateShortcut($linkPath)
    if ($old.Description -ne $marker) { throw 'An unrelated shortcut occupies the verifier path' }
}
& $Python $scriptPath --arm
if ($LASTEXITCODE -ne 0) { throw 'Could not arm sign-in verification' }
$link=$shell.CreateShortcut($linkPath)
$link.TargetPath=Join-Path ([IO.Path]::GetDirectoryName($Python)) 'pythonw.exe'
$link.Arguments='"'+$scriptPath+'" --check'
$link.WorkingDirectory=$PSScriptRoot
$link.Description=$marker
$link.Save()
# Prove a restart in this same session cannot be mistaken for a new sign-in.
& $Python $scriptPath --check
if ($LASTEXITCODE -ne 0) { throw 'Same-session verifier check failed' }
