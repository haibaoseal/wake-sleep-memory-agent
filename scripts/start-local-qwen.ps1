$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot)

if (-not $env:WS_HOME) { $env:WS_HOME = (Join-Path (Get-Location) '.local_ws') }
if (-not $env:WS_MODELS) { $env:WS_MODELS = (Join-Path $env:WS_HOME 'models') }
if (-not $env:WS_RUNTIME_PYTHON) { $env:WS_RUNTIME_PYTHON = '.venv\Scripts\python.exe' }
if ($env:WS_CONDA_DIR) {
    $env:PATH = "$($env:WS_CONDA_DIR)\Library\bin;$($env:WS_CONDA_DIR);" + $env:PATH
}

$env:WAKE_SLEEP_CONFIG = (Resolve-Path 'configs/local-qwen.yaml').ProviderPath
if (-not $env:HF_HOME) { $env:HF_HOME = (Join-Path $env:WS_HOME 'cache') }
if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
$env:OMP_NUM_THREADS = '2'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:PYTHONNOUSERSITE = '1'

$null = [IO.Directory]::CreateDirectory((Join-Path $env:WS_HOME 'state'))
$apiHost = if ($env:WS_API_HOST) { $env:WS_API_HOST } else { '127.0.0.1' }
$apiPort = if ($env:WS_API_PORT) { $env:WS_API_PORT } else { '8765' }

& $env:WS_RUNTIME_PYTHON -B -m uvicorn src.api.server:app --host $apiHost --port $apiPort
exit $LASTEXITCODE
