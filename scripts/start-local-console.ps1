$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path $PSScriptRoot)
$env:WAKE_SLEEP_API_URL = 'http://127.0.0.1:8765'
& '.\.venv\Scripts\python.exe' -m streamlit run src/api/dashboard.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
exit $LASTEXITCODE
