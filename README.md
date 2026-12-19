# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. The model is not loaded when the web server starts. Click **Start Model** in the page to load it; **Stop Model** releases the model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
pip install "transformers>=5.13.0" accelerate
pip install -r requirements-ui.txt
```

Run the ASR service and web app in separate terminals, using the same Python environment:

```powershell
# Terminal 1
python services\asr_service.py

# Terminal 2
python web_app.py
```

Open http://127.0.0.1:7860. The first launch of an LLM or the first transcription requires an internet connection to download the model files. The ASR service loads the local Qwen3-ASR-0.6B model on its first transcription through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Replies use **Browser voice** by default. To use the more natural local Qwen3-TTS voice, install its dependencies in a separate Python 3.12 environment and start the TTS service in another terminal:

```powershell
winget install --id Python.Python.3.12 --exact --source winget
$ttsEnv = "$env:LOCALAPPDATA\growingPEFT-tts"
py -3.12 -m venv $ttsEnv
& "$ttsEnv\Scripts\python.exe" -m pip install --upgrade pip
& "$ttsEnv\Scripts\python.exe" -m pip install -r requirements-tts.txt
& "$ttsEnv\Scripts\python.exe" services\tts_service.py
```

Keep that terminal running alongside the ASR service and web app, then select **Local neural voice (Qwen3-TTS)** in the page. The first synthesis downloads the Qwen3-TTS 0.6B model. Qwen3-TTS pins Transformers 4.57.3, so its dependencies are isolated from the main app's Transformers 5 installation and native ASR. Do not install `qwen-tts` into the main app environment or install the separate `qwen-asr` package there.

Speech recognition and synthesis run locally after their model files are downloaded. The web app, ASR service, and TTS service listen only on `127.0.0.1`.
