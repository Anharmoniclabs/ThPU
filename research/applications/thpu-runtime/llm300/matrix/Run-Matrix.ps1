param(
    [string]$Prompt='Hello',
    [ValidateRange(1,256)][int]$NewTokens=2,
    [ValidateSet(4,8,144)][int]$Tiles=8,
    [ValidateRange(1,4)][int]$Workers=3,
    [ValidateRange(0,64)][int]$ExpertLayers=1,
    [ValidateRange(64,2048)][int]$CacheMiB=512,
    [switch]$AuditMatrices,
    [string]$ModelDirectory='E:\AI-Models\GGUF\LLM\ThPU-Grok-1-314B-IQ2_XXS-modern',
    [string]$Results='E:\AI-Models\GGUF\LLM\ThPU-Grok-1-results',
    [string]$Runtime=''
)
$ErrorActionPreference='Stop'
function WslPath([string]$Path) {
    $converted=& wsl.exe -d Ubuntu --exec wslpath -a -u $Path
    if($LASTEXITCODE -ne 0){throw 'Path conversion failed'}
    $converted.Trim()
}
$script=WslPath (Join-Path $PSScriptRoot 'run.py')
if(-not $Runtime) {
    $Runtime=& wsl.exe -d Ubuntu --exec python3 -c "from pathlib import Path; print(Path.home()/'.local/share/thpu-grok314-matrix-v6/runtime')"
    if($LASTEXITCODE -ne 0){throw 'Cannot locate the WSL runtime'}
    $Runtime=$Runtime.Trim()
}
$model=WslPath $ModelDirectory
$result=WslPath (Join-Path $Results ('matrix-'+[DateTime]::Now.ToString('yyyyMMdd-HHmmss')+'-'+[Guid]::NewGuid().ToString('N').Substring(0,6)))
$encoded=[Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Prompt))
$arguments=@('-d','Ubuntu','--exec')
if($AuditMatrices){$arguments+=@('env','THPU_MATRIX_AUDIT=1')}
$arguments+=@('python3','-B',$script,'--runtime',$Runtime,'--directory',$model,
    '--out',$result,'--prompt-base64',$encoded,'--new-tokens',"$NewTokens",'--tiles',"$Tiles",
    '--workers',"$Workers",'--expert-layers',"$ExpertLayers",'--cache-mib',"$CacheMiB")
& wsl.exe @arguments
if($LASTEXITCODE -ne 0){throw "Matrix inference failed; evidence: $result"}
Write-Output "Evidence: $result"
