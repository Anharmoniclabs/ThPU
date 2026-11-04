[CmdletBinding()]
param([string]$BlenderExe = 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe')

$ErrorActionPreference = 'Stop'
& python -B (Join-Path $PSScriptRoot 'build.py')
if ($LASTEXITCODE -ne 0) { throw 'ThPU graphics build failed.' }
& python -B (Join-Path $PSScriptRoot 'verify.py')
if ($LASTEXITCODE -ne 0) { throw 'Topology or raster verification failed.' }
& $BlenderExe --background --factory-startup --python-exit-code 11 --python (Join-Path $PSScriptRoot 'blender_check.py')
if ($LASTEXITCODE -ne 0) { throw 'Blender integration check failed.' }
$latest = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'latest.json') -Raw | ConvertFrom-Json
$run = Join-Path $PSScriptRoot $latest.run
& $BlenderExe --background (Join-Path $run 'ThPU-GFX.blend') --python-exit-code 11 --python (Join-Path $PSScriptRoot 'check_saved.py')
if ($LASTEXITCODE -ne 0) { throw 'Saved Blender scene validation failed.' }
Write-Host ('Verified ThPU graphics output: ' + $run)
