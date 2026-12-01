@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set "CASES=%~1"
if "%CASES%"=="" set "CASES=eval.yaml"
".venv\Scripts\python.exe" "scripts\run_eval.py" "%CASES%"
exit /b %ERRORLEVEL%
