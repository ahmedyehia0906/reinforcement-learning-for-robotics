# SPDX-License-Identifier: Apache-2.0
# Start the dashboard server and open it in the default browser.
# Usage: .\dashboard\start_dashboard.ps1 -Port COM6   (use your robot's port; needs Python with pyserial)
# Set $env:BALA2_PYTHON to use a specific Python; the default is "python" from PATH.
param([string]$Port = "COM6")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = if ($env:BALA2_PYTHON) { $env:BALA2_PYTHON } else { "python" }
$env:PYTHONUTF8 = "1"
Start-Process "http://127.0.0.1:8765"
& $py "$here\dashboard_server.py" --port $Port
