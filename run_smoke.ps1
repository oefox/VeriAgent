$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:PYTHONUTF8 = "1"
$env:AGENT_PATH = "agent_eval.agent:DemoAgent"
Set-Location $ProjectRoot

& "$ProjectRoot\.venv\Scripts\python.exe" -m pytest tests/test_smoke.py -v
exit $LASTEXITCODE
