@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "TTS_PY=%LOCALAPPDATA%\growingPEFT-tts\Scripts\python.exe"

if not exist "%TTS_PY%" (
    echo TTS Python 3.12 environment was not found:
    echo   %TTS_PY%
    echo Install it using the instructions in README.md.
    pause
    exit /b 1
)

"%TTS_PY%" -c "import kokoro, misaki, en_core_web_sm" >nul 2>&1
if errorlevel 1 (
    echo Kokoro dependencies or the English G2P model are not installed.
    echo Run:
    echo   "%TTS_PY%" -m pip install -r "%PROJECT_ROOT%requirements-kokoro.txt"
    pause
    exit /b 1
)

py -3.15 -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python 3.15 was not found by the Python launcher.
    pause
    exit /b 1
)

start "GrowingPEFT ASR - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 services\asr_service.py"
start "GrowingPEFT Web App - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 web_app.py"
start "GrowingPEFT Kokoro TTS - Python 3.12" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT = 'https://hf-mirror.com' }; if ($env:TRANSFORMERS_CACHE) { $env:HF_HUB_CACHE = $env:TRANSFORMERS_CACHE }; if ($env:NO_PROXY) { $env:NO_PROXY += ',hf-mirror.com' } else { $env:NO_PROXY = 'hf-mirror.com' }; & (Join-Path $env:LOCALAPPDATA 'growingPEFT-tts\Scripts\python.exe') 'services\kokoro_service.py'"

echo Started the ASR service, web app, and Kokoro TTS in separate windows.
echo Open http://127.0.0.1:7860 to use the UI.
echo Press Ctrl+C in each service window to stop it.
