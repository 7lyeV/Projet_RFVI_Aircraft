@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lance d abord Setup.bat pour installer les dependances.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" demo_photos.py
pause
