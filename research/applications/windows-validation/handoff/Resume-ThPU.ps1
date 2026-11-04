# Run in Windows PowerShell 5.1 x64. Use -ReportPath to inspect a specific run.
[CmdletBinding()]
param(
    [ValidateSet('Inspect', 'Prepare', 'Run', 'GetSource')][string]$Action = 'Inspect',
    [string]$Bundle, [string]$BlenderExe, [string]$LocalRepo,
    [string]$ReportPath,
    [switch]$Rebuild
)
$ErrorActionPreference = 'Stop'
$revision = 'f21135922a7c0e3bd935ef95088b727478083e31'
$repo = 'https://github.com/Anharmoniclabs/ThPU.git'
$bundleHash = '045b98579571f3b32e54c1fce836caecc97b1d22311c386ed0e9d581c3a5776b'
$driverHash = 'e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2'
$tileHash = 'b04eeff9ebda7191a1775b9f148d83e02ed94ef41b1a9dbe311a96dd6839dd03'
$root = Join-Path $env:LOCALAPPDATA 'AnharmonicLabs/ThPU-Handoff'

function New-WorkFolder([string]$kind) {
    $path = Join-Path $root ($kind + '-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $path -Force | Out-Null
    return $path
}
function Check-Hash([string]$file, [string]$expected) {
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $expected) {
        throw "Unexpected SHA-256 for $file"
    }
}

if ($Action -eq 'Inspect') {
    if ($Rebuild) { throw 'Use -Rebuild with Prepare or Run.' }
    if (!$ReportPath) {
        throw 'Supply -ReportPath with the report.json from the Windows run you want to inspect.'
    }
    $result = Get-Content -LiteralPath $ReportPath -Raw -ErrorAction Stop | ConvertFrom-Json
    $result | ConvertTo-Json -Depth 6 | Write-Output
    $counts = @($result.tile_qmuls)
    $gl = [regex]::Match([string]$result.gl_version, '(\d+\.\d+)')
    $validGL = $gl.Success -and ([version]$gl.Value -ge [version]'4.3')
    if ($result.status -ne 'PASS' -or $result.os -ne 'win32' -or
        $result.blender -notmatch '^5\.2(\.|\s|$)' -or $result.backend -ne 'OPENGL' -or
        $result.renderer -notmatch 'llvmpipe' -or !$validGL -or
        $result.viewport_draw_observed -ne $true -or $result.evaluated_mesh_matches -ne $true -or
        $result.vertices -ne 8 -or $null -eq $result.reference_max_error -or $result.reference_max_error -ne 0 -or
        $counts.Count -ne 4 -or @($counts | Where-Object { $_ -le 0 }).Count -gt 0) {
        throw "The selected report does not confirm the Windows viewport checks: $ReportPath"
    }
    Write-Output "Confirmed Windows viewport result in $ReportPath"
    return
}

if ($Action -eq 'GetSource') {
    if ($Rebuild) { throw 'Use -Rebuild with Prepare or Run for the Windows DLL.' }
    Get-Command git -ErrorAction Stop | Out-Null
    if ($LocalRepo) { $repo = (Get-Item -LiteralPath $LocalRepo).FullName }
    $checkout = Join-Path (New-WorkFolder 'source') 'ThPU'
    & git clone --no-checkout --no-hardlinks -- $repo $checkout
    if ($LASTEXITCODE -ne 0) { throw "Git clone failed. Source: $repo" }
    & git -C $checkout rev-parse --verify --quiet "${revision}^{commit}" | Out-Null
    if ($LASTEXITCODE -ne 0) {
        & git -C $checkout fetch 'https://github.com/Anharmoniclabs/ThPU.git' 'refs/pull/6/head'
        if ($LASTEXITCODE -ne 0) { throw 'Cannot fetch PR 6 using the current Git credentials.' }
    }
    & git -C $checkout checkout --detach $revision
    if ($LASTEXITCODE -ne 0) { throw "Cannot check out $revision." }
    $actual = & git -C $checkout rev-parse HEAD
    if ($LASTEXITCODE -ne 0 -or $actual -ne $revision) { throw 'Checkout revision mismatch.' }
    Write-Output "Full source: $checkout"
    Write-Output "Revision: $actual"
    return
}

if ($Bundle) {
    $zip = (Get-Item -LiteralPath $Bundle).FullName
} else {
    $folders = @($PSScriptRoot, (Join-Path $env:USERPROFILE 'Downloads'))
    $zip = $null
    foreach ($folder in $folders) {
        if (!(Test-Path -LiteralPath $folder -PathType Container)) { continue }
        foreach ($candidate in (Get-ChildItem -LiteralPath $folder -Filter 'ThPU_OptiPlex_Blender_52*.zip' -File)) {
            if ($candidate.Length -eq 22381944 -and
                (Get-FileHash -Algorithm SHA256 -LiteralPath $candidate.FullName).Hash -eq $bundleHash) {
                $zip = $candidate.FullName
                break
            }
        }
        if ($zip) { break }
    }
    if (!$zip) { throw 'Use the offline ZIP inside the handoff kit, or supply it with -Bundle.' }
}
Check-Hash $zip $bundleHash
$runtime = New-WorkFolder 'runtime'
Expand-Archive -LiteralPath $zip -DestinationPath $runtime -ErrorAction Stop
Check-Hash (Join-Path $runtime 'mesa/opengl32.dll') $driverHash
Check-Hash (Join-Path $runtime 'thpu_matrix.dll') $tileHash
Write-Output "Verified offline runtime: $runtime"

if ($Rebuild) {
    $zig = (Get-Command zig -CommandType Application -ErrorAction Stop).Source
    $version = & $zig version
    if ($LASTEXITCODE -ne 0 -or $version -ne '0.13.0') { throw 'Source rebuild requires Zig 0.13.0.' }
    $output = Join-Path $runtime 'rebuilt.dll'
    Push-Location -LiteralPath (Join-Path $runtime 'src')
    try {
        & $zig c++ -target x86_64-windows-gnu -std=c++17 -O2 -ffp-contract=off -shared -s -Iinclude -Imath emulator/isa.cpp math/matrix.cpp thpu_matrix.def -o $output
        if ($LASTEXITCODE -ne 0) { throw 'Windows x64 DLL compilation failed.' }
    } finally { Pop-Location }
    # Replace only the fresh run copy. The input archive retains the shipped DLL.
    Copy-Item -LiteralPath $output -Destination (Join-Path $runtime 'thpu_matrix.dll') -Force
    Write-Output ('Rebuilt tile DLL SHA-256: ' + (Get-FileHash -LiteralPath $output -Algorithm SHA256).Hash)
}
if ($Action -eq 'Prepare') { return }
if ($env:OS -ne 'Windows_NT' -or ![Environment]::Is64BitProcess) {
    throw 'Start the viewport using native 64-bit Windows PowerShell in the interactive desktop session.'
}
$launcher = Join-Path $runtime 'Launch.ps1'
$launchArgs = '-NoProfile -STA -ExecutionPolicy Bypass -File "' + $launcher + '"'
if ($BlenderExe) {
    $exe = (Get-Item -LiteralPath $BlenderExe).FullName
    $launchArgs += ' -BlenderExe "' + $exe + '"'
}
$runs = Join-Path $env:LOCALAPPDATA 'AnharmonicLabs/ThPU-Blender/runs'
$windowsPS = Join-Path $env:SystemRoot 'System32/WindowsPowerShell/v1.0/powershell.exe'
$child = Start-Process -FilePath $windowsPS -ArgumentList $launchArgs -WorkingDirectory $runtime -PassThru
Write-Output "Started launcher PID $($child.Id). The launcher prints the exact run folder."
Write-Output "Read the new run under $runs. Wait for report.json with status PASS or FAIL."
