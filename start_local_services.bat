@echo off
setlocal

set "PROJECT_ROOT=%~dp0"

py -3.15 -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python 3.15 was not found by the Python launcher.
    pause
    exit /b 1
)

start "GrowingPEFT ASR - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 services\asr_service.py"
start "GrowingPEFT Web App - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 web_app.py"

echo Started the ASR service and web app in separate windows.
echo Open http://127.0.0.1:7860 to use the UI.
echo Press Ctrl+C in each service window to stop it.
