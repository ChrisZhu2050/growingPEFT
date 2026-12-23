@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
for %%I in ("%PROJECT_ROOT%..\cosyvoice-experiment") do set "COSYVOICE_ROOT=%%~fI"
set "COSYVOICE_PYTHON=%COSYVOICE_ROOT%\.venv\Scripts\python.exe"
set "COSYVOICE_MODEL=%COSYVOICE_ROOT%\models\Fun-CosyVoice3-0.5B-2512\cosyvoice3.yaml"
if not defined COSYVOICE_LOAD_TRT set "COSYVOICE_LOAD_TRT=0"

py -3.15 -c "import sys" >nul 2>&1
if errorlevel 1 (
    echo Python 3.15 was not found by the Python launcher.
    pause
    exit /b 1
)

if not exist "%COSYVOICE_PYTHON%" (
    echo CosyVoice Python environment was not found: "%COSYVOICE_PYTHON%"
    echo Set up the environment in the sibling cosyvoice-experiment directory first.
    pause
    exit /b 1
)

if not exist "%COSYVOICE_MODEL%" (
    echo CosyVoice3 model was not found: "%COSYVOICE_MODEL%"
    pause
    exit /b 1
)

start "GrowingPEFT ASR - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 services\asr_service.py"
start "GrowingPEFT Web App - Python 3.15" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "py -3.15 web_app.py"

echo Waiting for the chat and ASR models to finish loading before starting CosyVoice...
powershell.exe -NoProfile -Command "$deadline = (Get-Date).AddMinutes(15); do { try { $asr = Invoke-RestMethod 'http://127.0.0.1:7862/health' -TimeoutSec 2; $chat = Invoke-RestMethod 'http://127.0.0.1:7860/api/status' -TimeoutSec 2; if ($asr.error -or $chat.error) { exit 2 }; if ($asr.model_loaded -and $chat.loaded) { exit 0 } } catch { }; Start-Sleep -Seconds 5 } while ((Get-Date) -lt $deadline); exit 1"
if errorlevel 1 (
    echo Chat or ASR failed, or did not become ready in 15 minutes. CosyVoice was not started.
    echo Check their service windows, then run this script again.
    pause
    exit /b 1
)

start "GrowingPEFT CosyVoice - Python 3.10" /D "%PROJECT_ROOT%" powershell.exe -NoExit -NoProfile -Command "$env:COSYVOICE_EXPERIMENT_DIR='%COSYVOICE_ROOT%'; & '%COSYVOICE_PYTHON%' '%PROJECT_ROOT%services\cosyvoice_service.py'"

echo CosyVoice TensorRT acceleration: %COSYVOICE_LOAD_TRT%
echo Started the ASR service and web app; CosyVoice is loading and warming up in its own window.
echo Open http://127.0.0.1:7860 to use the UI.
echo Press Ctrl+C in each service window to stop it.
