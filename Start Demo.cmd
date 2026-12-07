@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv
    if errorlevel 1 goto failed
)

if not exist ".venv\demo-installed" (
    echo Installing the demo dependencies. This may take a few minutes.
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    type nul > ".venv\demo-installed"
)

".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0

:failed
echo The demo could not start. See the error above and the setup instructions in README.md.
pause
exit /b 1
