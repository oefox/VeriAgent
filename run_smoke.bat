@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set AGENT_PATH=agent_eval.agent:DemoAgent
".venv\Scripts\python.exe" -m pytest tests\test_smoke.py -v
exit /b %ERRORLEVEL%
