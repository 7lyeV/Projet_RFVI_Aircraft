@echo off
setlocal
cd /d "%~dp0"
set "BASEPY=C:\Users\pc\AppData\Local\Programs\Python\Python312\python.exe"
if exist "%BASEPY%" (
  "%BASEPY%" -m venv .venv
) else (
  py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if errorlevel 1 goto failed
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
python -m pip install -r requirements-demo.txt
if errorlevel 1 goto failed
echo.
echo Installation terminee. Lance maintenant "Lancer demo photos.bat".
pause
exit /b 0
:failed
echo.
echo Installation interrompue. Verifie Python 3.12 et ta connexion Internet.
pause
exit /b 1
