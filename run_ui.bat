@echo off
setlocal
title VeriAgent
cd /d "%~dp0"
set PYTHONUTF8=1
".venv\Scripts\streamlit.exe" run "ui\app.py"
