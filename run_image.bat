@echo off
setlocal
cd /d "%~dp0"
if "%~1"=="" (
  echo Usage: run_image.bat "C:\chemin\photo.jpg"
  exit /b 2
)
".venv\Scripts\python.exe" -m src.inference --image "%~1" --output "results\predictions\prediction.jpg"
