@echo off
rem Opens the orbit-rl-lab 3D editor in the browser. Close this window to stop it.
cd /d "%~dp0"
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"
start "" http://127.0.0.1:8765/
"%PY%" editor\server.py
pause
