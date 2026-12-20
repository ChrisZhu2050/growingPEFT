# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. The model is not loaded when the web server starts. Click **Start Model** in the page to load it; **Stop Model** releases the model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements-ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service, web app, and Qwen TTS service in separate windows. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service. The ASR service and web app use Python 3.15. Do not use the separate `growingPEFT-tts` environment for them; it pins Transformers 4.57.3, which does not support the main app's Qwen3.5 model.

Open http://127.0.0.1:7860. The first launch of an LLM or the first transcription requires an internet connection to download the model files. The ASR service loads the local Qwen3-ASR-0.6B model on its first transcription through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Replies use **Local neural voice (Qwen3-TTS)** by default and fall back to browser speech if the TTS service is unavailable. To enable local TTS, install its dependencies once in a separate Python 3.12 environment:

```powershell
winget install --id Python.Python.3.12 --exact --source winget
$ttsEnv = "$env:LOCALAPPDATA\growingPEFT-tts"
py -3.12 -m venv $ttsEnv
& "$ttsEnv\Scripts\python.exe" -m pip install --upgrade pip
& "$ttsEnv\Scripts\python.exe" -m pip install -r requirements-tts.txt
```

After setup, `start_local_services.bat` applies the mirror/cache settings and starts TTS alongside the ASR service and web app. The first synthesis downloads the Qwen3-TTS 0.6B model. Qwen3-TTS pins Transformers 4.57.3, so its dependencies are isolated from the main app's Transformers 5 installation and native ASR. Do not install `qwen-tts` into the main app environment or install the separate `qwen-asr` package there.

Speech recognition and synthesis run locally after their model files are downloaded. The web app, ASR service, and TTS service listen only on `127.0.0.1`.
