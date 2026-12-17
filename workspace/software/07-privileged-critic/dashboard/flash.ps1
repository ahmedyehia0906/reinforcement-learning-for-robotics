# SPDX-License-Identifier: Apache-2.0
# Rebuild and flash the dashboard firmware. Stops the dashboard server first (it holds the serial port).
# Needs arduino-cli with the esp32 core 3.3.12 and the M5Unified/M5GFX libraries installed (core 4.0.0 fails to build).
# Set $env:BALA2_PYTHON to pick a Python, $env:ARDUINO_DIRECTORIES_DATA to use a pinned arduino-cli data folder.
param([string]$Port = "COM6")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = if ($env:BALA2_PYTHON) { $env:BALA2_PYTHON } else { "python" }
$a = if ($env:ARDUINO_CLI) { $env:ARDUINO_CLI } else { "arduino-cli" }
$fqbn = "esp32:esp32:m5stack_fire"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "dashboard_server.py" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
& $py "$here\make_policies.py"
& $a compile --fqbn $fqbn --output-dir "$here\build" "$here\firmware\balance_bot_dashboard"
if ($LASTEXITCODE -ne 0) { throw "compile failed, nothing uploaded" }
& $a upload -p $Port --fqbn $fqbn --input-dir "$here\build"
