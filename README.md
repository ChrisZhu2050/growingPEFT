# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services automatically begins loading the default TACTutor chat model, Qwen3-ASR, and Kokoro TTS. Text chat becomes available when the chat model is ready; microphone and voice controls become available as their respective speech models finish loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements-ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service, web app, and Kokoro TTS service in separate windows. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service. The ASR service and web app use Python 3.15. Do not use the separate `growingPEFT-tts` environment for them; it pins Transformers 4.57.3, which does not support the main app's Qwen3.5 model.

Open http://127.0.0.1:7860. The first launch requires an internet connection to download the model files and can take several minutes. The ASR service loads the local Qwen3-ASR-0.6B model during startup through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Kokoro streams generated speech sentence-by-sentence; select a female or male voice, and the matching Mandarin or English voice is selected automatically. To enable local TTS, install its dependencies once in a separate Python 3.12 environment:

```powershell
winget install --id Python.Python.3.12 --exact --source winget
$ttsEnv = "$env:LOCALAPPDATA\growingPEFT-tts"
py -3.12 -m venv $ttsEnv
& "$ttsEnv\Scripts\python.exe" -m pip install --upgrade pip
& "$ttsEnv\Scripts\python.exe" -m pip install -r requirements-tts.txt
& "$ttsEnv\Scripts\python.exe" -m pip install -r requirements-kokoro.txt
```

After setup, `start_local_services.bat` applies the mirror/cache settings and starts TTS alongside the ASR service and web app. Kokoro downloads its English and Mandarin model weights and selected voice packs during startup. The Kokoro requirements also install the spaCy English model needed by Misaki's English phonemizer, using its pinned wheel to avoid spaCy's runtime compatibility lookup. The existing Qwen TTS service remains available as a rollback option: change the batch file to launch `services\tts_service.py` instead of `services\kokoro_service.py`. To remove Kokoro, uninstall `kokoro`, `misaki`, and `en-core-web-sm`.

Voice-chat replies are kept concise to reduce generation and speech time. Kokoro sends each generated sentence to the browser as soon as it is ready, avoiding the long wait and pauses between separate TTS requests. Service logs report ASR, chat-token generation, and per-sentence TTS generation durations.

Speech recognition and synthesis run locally after their model files are downloaded. The web app, ASR service, and TTS service listen only on `127.0.0.1`.
