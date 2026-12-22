# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services automatically begins loading the default TACTutor chat model, Qwen3-ASR, and Qwen3-TTS for both English and Chinese. Text chat becomes available when the chat model is ready; microphone and voice controls become available as their respective speech models finish loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements-ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service, web app, and Qwen3-TTS in separate windows. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service. The ASR service and web app use Python 3.15. Do not use the separate `growingPEFT-tts` environment for them; it pins Transformers 4.57.3, which does not support the main app's Qwen3.5 model.

Open http://127.0.0.1:7860. The first launch requires an internet connection to download the model files and can take several minutes. The ASR service loads the local Qwen3-ASR-0.6B model during startup through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Replies in both languages use Qwen3-TTS; choose Serena or Ryan. To enable local TTS, install its dependencies once in a separate Python 3.12 environment:

```powershell
winget install --id Python.Python.3.12 --exact --source winget
$ttsEnv = "$env:LOCALAPPDATA\growingPEFT-tts"
py -3.12 -m venv $ttsEnv
& "$ttsEnv\Scripts\python.exe" -m pip install --upgrade pip
& "$ttsEnv\Scripts\python.exe" -m pip install -r requirements-tts.txt
```

After setup, `start_local_services.bat` applies the mirror/cache settings and starts Qwen3-TTS alongside ASR and the web app. The Qwen3-TTS model is downloaded on first startup.

On Windows, Qwen3-TTS may print missing SoX and flash-attn notices while importing its optional 25Hz tokenizer. This app uses the 12Hz CustomVoice model, so those notices are non-fatal and do not describe the active inference path. The TTS service logs generated audio duration and synthesis time for performance checks.

Voice-chat replies are kept concise to reduce generation and speech time. Service logs report ASR, chat-token generation, and TTS generation durations.

Speech recognition and synthesis run locally after their model files are downloaded. The web app, ASR service, and TTS service listen only on `127.0.0.1`.
