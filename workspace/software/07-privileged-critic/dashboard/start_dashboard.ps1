# Start the dashboard server (robot on COM6) and open it in the default browser.
param([string]$Port = "COM6")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONUTF8 = "1"
Start-Process "http://127.0.0.1:8765"
& "$HOME\bala2\venv\Scripts\python.exe" "$here\dashboard_server.py" --port $Port
