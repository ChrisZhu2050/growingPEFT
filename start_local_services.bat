@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
for %%I in ("%PROJECT_ROOT%..\omnivoice-experiment") do set "OMNIVOICE_ROOT=%%~fI"
set "OMNIVOICE_PYTHON=%OMNIVOICE_ROOT%\.venv\Scripts\python.exe"
set "OMNIVOICE_REFERENCE=%OMNIVOICE_ROOT%\default_reference.wav"

py -3.15 -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python 3.15 was not found by the Python launcher.
    pause
    exit /b 1
)

if not exist "%OMNIVOICE_PYTHON%" (
    echo OmniVoice Python environment was not found: "%OMNIVOICE_PYTHON%"
    echo Set up the environment in the sibling omnivoice-experiment directory first.
    pause
    exit /b 1
)
if not exist "%OMNIVOICE_REFERENCE%" (
    echo OmniVoice reference voice was not found: "%OMNIVOICE_REFERENCE%"
    pause
    exit /b 1
)

start "GrowingPEFT ASR - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 services\asr_service.py"
start "GrowingPEFT Web App - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "if (-not $env:HF_ENDPOINT) { $env:HF_ENDPOINT='https://hf-mirror.com' }; $env:HF_HUB_DOWNLOAD_TIMEOUT='600'; py -3.15 web_app.py"

echo Waiting for the chat and ASR models to finish loading before starting OmniVoice...
powershell.exe -NoProfile -Command "$deadline = (Get-Date).AddMinutes(15); do { try { $asr = Invoke-RestMethod 'http://127.0.0.1:7862/health' -TimeoutSec 2; $chat = Invoke-RestMethod 'http://127.0.0.1:7860/api/status' -TimeoutSec 2; if ($asr.error -or $chat.error) { exit 2 }; if ($asr.model_loaded -and $chat.loaded) { exit 0 } } catch { }; Start-Sleep -Seconds 5 } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (
    echo Chat or ASR failed, or did not become ready in 15 minutes. The TTS service was not started.
    echo Check their service windows, then run this script again.
    pause
    exit /b 1
)

start "GrowingPEFT OmniVoice - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "$env:HF_ENDPOINT='https://hf-mirror.com'; $env:HF_XET_HIGH_PERFORMANCE='1'; $env:HF_HUB_DOWNLOAD_TIMEOUT='600'; & '%OMNIVOICE_PYTHON%' '%PROJECT_ROOT%services\omnivoice_service.py'"
echo TTS backend: OmniVoice
echo Started the ASR service and web app; the selected TTS model is loading in its own window.
echo Open http://127.0.0.1:7860 to use the UI.
echo Press Ctrl+C in each service window to stop it.
