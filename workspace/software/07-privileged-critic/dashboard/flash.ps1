# Rebuild and flash the dashboard firmware. Stops the dashboard server first (it holds the serial port).
param([string]$Port = "COM6")
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:ARDUINO_DIRECTORIES_DATA = "$HOME\bala2\arduino15-pinned"
$a = "$HOME\bala2\tools\arduino-cli.exe"
$fqbn = "esp32:esp32:m5stack_fire"
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match "dashboard_server.py" } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
& "$HOME\bala2\venv\Scripts\python.exe" "$here\make_policies.py"
& $a compile --fqbn $fqbn --output-dir "$here\build" "$here\firmware\balance_bot_dashboard"
& $a upload -p $Port --fqbn $fqbn --input-dir "$here\build"
