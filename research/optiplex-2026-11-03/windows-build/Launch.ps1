# Windows PowerShell 5.1 / Windows 10 x64
[CmdletBinding()]
param([string]$BlenderExe)

$ErrorActionPreference = 'Stop'
$bundledDriver = Join-Path (Join-Path $PSScriptRoot 'mesa') 'opengl32.dll'
$dllHash = 'e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2'
$root = Join-Path $env:LOCALAPPDATA 'AnharmonicLabs\ThPU-Blender'
$runId = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$outputDir = Join-Path $root "runs\$runId"
$stage = Join-Path $root "staging\$runId"
$log = Join-Path $outputDir 'launcher.log'

function Write-Status([string]$message) {
    Write-Host $message
    Add-Content -LiteralPath $log -Value ("{0:o}  {1}" -f (Get-Date), $message)
}

function Assert-Digest([string]$path, [string]$expected) {
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected) {
        throw "SHA-256 mismatch: $path. Expected $expected."
    }
}

function Find-Blender {
    if ($BlenderExe) { return (Get-Item -LiteralPath $BlenderExe).FullName }
    $standard = Join-Path $env:ProgramFiles 'Blender Foundation\Blender 5.2\blender.exe'
    if ([IO.File]::Exists($standard)) { return $standard }
    Add-Type -AssemblyName System.Windows.Forms
    $picker = New-Object System.Windows.Forms.OpenFileDialog
    try {
        $picker.Title = 'Choose blender.exe in your Blender 5.2 installation'
        $picker.Filter = 'Blender 5.2 executable|blender.exe'
        if ($picker.ShowDialog() -ne [Windows.Forms.DialogResult]::OK) {
            throw 'Blender selection cancelled.'
        }
        return $picker.FileName
    } finally { $picker.Dispose() }
}

function Install-LocalOpenGL([string]$sourceDll, [string]$stageDir) {
    $destination = Join-Path $stageDir 'opengl32.dll'
    Copy-Item -LiteralPath $sourceDll -Destination $destination -ErrorAction Stop
    Assert-Digest $destination $dllHash
}

$stageOwned = $false
$mayCleanStage = $true
$exitCode = 1
try {
    [IO.Directory]::CreateDirectory($outputDir) | Out-Null
    Write-Status "Run evidence: $outputDir"
    if (![Environment]::Is64BitProcess) { throw 'Run Start.cmd in 64-bit Windows Explorer.' }
    $probe = Join-Path $PSScriptRoot 'probe.py'
    foreach ($item in @($probe, (Join-Path $PSScriptRoot 'thpu_matrix.dll'))) {
        if (![IO.File]::Exists($item)) { throw "Missing $item. Extract the entire test ZIP before launching." }
    }
    $selected = Find-Blender
    $sourceDir = [IO.Path]::GetDirectoryName($selected)
    if ([IO.Path]::GetFileName($selected) -ine 'blender.exe' -or
        ![IO.Directory]::Exists((Join-Path $sourceDir '5.2\scripts'))) {
        throw 'Select the real blender.exe from a complete 64-bit Blender 5.2 installation.'
    }
    if ($stage.StartsWith($sourceDir.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'The Blender installation folder must be separate from the temporary workspace.'
    }
    Write-Status "Blender source: $selected"
    if (![IO.File]::Exists($bundledDriver)) {
        throw 'The bundled mesa\opengl32.dll is missing. Extract the entire updated offline ZIP to a fresh folder.'
    }
    Assert-Digest $bundledDriver $dllHash
    Write-Status 'Bundled Mesa verified. Using the offline driver.'
    if ([IO.Directory]::Exists($stage)) { throw "Staging path already exists: $stage" }
    [IO.Directory]::CreateDirectory($stage) | Out-Null
    $stageOwned = $true
    Write-Status 'Copying Blender to a temporary private folder. This can take a minute.'
    $copyLog = Join-Path $outputDir 'copy.log'
    & "$env:SystemRoot\System32\robocopy.exe" $sourceDir $stage /E /XJ /R:1 /W:1 /NFL /NDL /NJH /NP "/LOG:$copyLog" /XF opengl32.dll
    if ($LASTEXITCODE -ge 8) { throw "Could not stage Blender (robocopy $LASTEXITCODE). See $copyLog" }
    Install-LocalOpenGL $bundledDriver $stage
    $exe = Join-Path $stage 'blender.exe'
    $sourceDigest = (Get-FileHash -LiteralPath $selected -Algorithm SHA256).Hash
    Assert-Digest $exe $sourceDigest
    Write-Status "Blender EXE SHA-256: $sourceDigest; Mesa opengl32.dll SHA-256: $dllHash"

    $env:GALLIUM_DRIVER = 'llvmpipe'
    $env:LIBGL_ALWAYS_SOFTWARE = '1'
    [Environment]::SetEnvironmentVariable('MESA_GL_VERSION_OVERRIDE', $null, 'Process')
    [Environment]::SetEnvironmentVariable('MESA_GLSL_VERSION_OVERRIDE', $null, 'Process')
    $env:THPU_OPTIPLEX_ROOT = $PSScriptRoot
    $env:THPU_OPTIPLEX_OUTPUT = $outputDir
    $env:BLENDER_USER_RESOURCES = Join-Path $outputDir 'blender-user'
    [IO.Directory]::CreateDirectory($env:BLENDER_USER_RESOURCES) | Out-Null
    $env:BLENDER_USER_CONFIG = Join-Path $env:BLENDER_USER_RESOURCES 'config'
    [IO.Directory]::CreateDirectory($env:BLENDER_USER_CONFIG) | Out-Null
    $arguments = '--factory-startup --gpu-backend opengl --python-exit-code 11 --python "' + $probe + '"'
    $stdout = Join-Path $outputDir 'blender-stdout.log'
    $stderr = Join-Path $outputDir 'blender-stderr.log'
    $reportPath = Join-Path $outputDir 'report.json'
    Write-Status 'Opening the real Blender viewport. This console will print the result while Blender is open.'
    $mayCleanStage = $false
    $viewportTimer = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $exe -WorkingDirectory $stage -ArgumentList $arguments -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    # Keep an open handle so Windows PowerShell 5.1 can read ExitCode after exit.
    $null = $p.Handle
    $previousStatus = ''
    while (!$p.WaitForExit(750)) {
        if (![IO.File]::Exists($reportPath)) { continue }
        try { $liveReport = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json }
        catch { continue } # A write may still be in flight.
        if (!$liveReport.status -or $liveReport.status -eq $previousStatus) { continue }
        $previousStatus = $liveReport.status
        if ($previousStatus -eq 'PASS') {
            Write-Status ('Probe PASS observed {0:N1}s after launch (0.75s polling). Orbit the cube and close Blender when finished. Choose Discard if prompted.' -f $viewportTimer.Elapsed.TotalSeconds)
        } else {
            Write-Status "Probe status: $previousStatus. Details: $reportPath"
        }
    }
    $p.WaitForExit()
    $p.Refresh()
    $mayCleanStage = $true
    if ($p.ExitCode -ne 0) { throw "Blender exited with code $($p.ExitCode). See blender-stderr.log." }
    if (![IO.File]::Exists($reportPath)) { throw 'No report.json. The app exited before the viewport probe completed.' }
    $report = Get-Content -LiteralPath $reportPath -Raw | ConvertFrom-Json
    if ($report.status -ne 'PASS') { throw "The probe reported $($report.status). Open $reportPath for details." }
    Write-Status "PASS. Viewport evidence: $reportPath"
    $exitCode = 0
} catch {
    Write-Host "FAILED: $($_.Exception.Message)" -ForegroundColor Red
    if ([IO.Directory]::Exists($outputDir)) {
        Add-Content -LiteralPath $log -Value ("FAILED: " + $_.Exception.Message)
        Write-Host "Run folder: $outputDir"
    }
} finally {
    if ($stageOwned -and $mayCleanStage -and [IO.Directory]::Exists($stage)) {
        try { Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction Stop }
        catch { Write-Host "Temporary Blender copy still present: $stage" }
    }
}
exit $exitCode
