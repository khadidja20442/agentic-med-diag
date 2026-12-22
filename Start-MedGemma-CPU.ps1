param(
    [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA 'MedGraphRAG\llama.cpp'),
    [string]$ModelDir = (Join-Path $env:LOCALAPPDATA 'MedGraphRAG\models'),
    [ValidateRange(1,64)][int]$Threads = 4
)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $RuntimeDir 'llama-server.exe'
$model = Join-Path $ModelDir 'medgemma-4b-it-Q4_K_M.gguf'
$projector = Join-Path $ModelDir 'mmproj-F16.gguf'
foreach ($f in @($exe,$model,$projector)) {
    if (-not (Test-Path -LiteralPath $f -PathType Leaf)) { throw "Missing: $f (see LOCAL_CPU_GUIDE.md)" }
}
$free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
if ($free -lt 8) { throw "Only $([math]::Round($free,2)) GiB available. Close unused programs and target 8 GiB free before starting." }
& $exe -m $model --mmproj $projector --alias medgemma-local --host 127.0.0.1 --port 8081 -ngl 0 --no-mmproj-offload -t $Threads -c 4096 -np 1 -b 256 -ub 128
