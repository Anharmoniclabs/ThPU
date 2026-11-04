#requires -Version 5.1
<#
.SYNOPSIS
Call the installed native canonical RFT engine through ThPU compute.
.EXAMPLE
.\Run-RFT.ps1 Forward -InputPath .\signal.json -OutputDirectory .\transform-result
#>
[CmdletBinding()]
param(
    [Parameter(Position=0)][ValidateSet('Start','Status','Forward')][string]$Action = 'Status',
    [string]$InputPath,
    [string]$OutputDirectory,
    [string]$Distribution = 'Ubuntu'
)
$ErrorActionPreference = 'Stop'
if ($Action -eq 'Forward' -and -not $InputPath) { throw 'Pass -InputPath containing 1-1024 real samples as a JSON array.' }
if ($Action -ne 'Forward' -and ($InputPath -or $OutputDirectory)) { throw 'Input and output paths apply to Forward.' }
function Convert-WslPath([string]$Path) {
    $converted = & wsl.exe -d $Distribution --exec wslpath -a $Path.Replace('\','/')
    if ($LASTEXITCODE -ne 0) { throw 'Unable to convert the path for WSL.' }
    return ($converted -join '').Trim()
}
$client = Convert-WslPath (Join-Path $PSScriptRoot 'client.py')
$arguments = @('-d',$Distribution,'--exec','python3','-B',$client,$Action.ToLowerInvariant())
if ($InputPath) { $arguments += @('--input',(Convert-WslPath (Get-Item -LiteralPath $InputPath -ErrorAction Stop).FullName)) }
if ($OutputDirectory) {
    if ([IO.Path]::IsPathRooted($OutputDirectory)) { $outputPath = [IO.Path]::GetFullPath($OutputDirectory) }
    else { $outputPath = [IO.Path]::GetFullPath((Join-Path (Get-Location).Path $OutputDirectory)) }
    if (Test-Path -LiteralPath $outputPath) { throw 'Choose a new output directory.' }
    $arguments += @('--out',(Convert-WslPath $outputPath))
}
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Canonical engine returned exit code $LASTEXITCODE." }
