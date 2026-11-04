param(
    [ValidateNotNullOrEmpty()][string]$Prompt = 'The meaning of life is',
    [ValidateRange(1,256)][int]$NewTokens = 2,
    [ValidateRange(1,4)][int]$Threads = 3,
    [string]$ModelDirectory = 'E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS-modern',
    [string]$Runtime = '',
    [string]$Results = 'E:\AI-Models\GGUF\LLM\ThPU-Grok-1-results',
    [switch]$Compare,
    [switch]$FullVerify
)
$ErrorActionPreference = 'Stop'
function Convert-ToWslPath([string]$Path) {
    $value = & wsl.exe -d Ubuntu --exec wslpath -a -u $Path
    if ($LASTEXITCODE -ne 0) { throw "WSL path conversion failed" }
    return $value.Trim()
}
$script = Convert-ToWslPath (Join-Path $PSScriptRoot 'run.py')
if (-not $Runtime) {
    $Runtime = & wsl.exe -d Ubuntu --exec python3 -c "from pathlib import Path; print(Path.home()/'.local/share/thpu-grok314-v2/runtime')"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot locate the WSL user runtime' }
    $Runtime = $Runtime.Trim()
}
$models = Convert-ToWslPath $ModelDirectory
$result = Convert-ToWslPath (Join-Path $Results ([DateTime]::Now.ToString('yyyyMMdd-HHmmss')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,6)))
$promptData = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt))
$arguments = @('-d','Ubuntu','--exec','python3','-B',$script,'--directory',$models,'--runtime',$Runtime,
               '--out',$result,'--prompt-base64',$promptData,'--new-tokens',"$NewTokens",'--threads',"$Threads")
if ($Compare) { $arguments += '--compare' }
if (-not $FullVerify) { $arguments += '--verified-download' }
if (Test-Path -LiteralPath (Join-Path $ModelDirectory 'conversion.json')) { $arguments += '--converted' }
& wsl.exe @arguments
if ($LASTEXITCODE -ne 0) { throw "Grok run failed. Evidence: $result" }
Write-Output "Evidence: $result"
