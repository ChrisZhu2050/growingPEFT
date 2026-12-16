# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. The model is not loaded when the web server starts. Click **Start Model** in the page to load it; **Stop Model** releases the model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
pip install "transformers>=5.13.0" accelerate
pip install -r requirements-ui.txt
python web_app.py
```

Open http://127.0.0.1:7860. The first launch of an LLM or the first transcription requires an internet connection to download the model files. Speech recognition uses the local Qwen3-ASR-0.6B model through Transformers' native integration and selects Chinese or English automatically.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Replies use the local neural voice (Qwen3-TTS) by default; choose a speaker, or switch to **Browser voice**. The first neural synthesis downloads the Qwen3-TTS 0.6B model. Speech content is not sent to a speech service.

Qwen3-TTS is an optional, experimental integration. The current environment uses Python 3.15 and Transformers 5.27.1, while upstream pins `transformers==4.57.3` and lists Python support through 3.13. It may therefore fail to load. Do not install `qwen-tts` with its dependencies in the existing environment: that can downgrade Transformers and break chat model loading. To experiment, install the package without dependency resolution, then make sure its runtime dependencies (`accelerate`, `librosa`, `torchaudio`, `soundfile`, `sox`, `onnxruntime`, and `einops`) are available; install a `torchaudio` build matching the installed PyTorch:

```powershell
pip install --no-deps qwen-tts==0.1.1
```

The ASR path uses the native Transformers implementation; do not install the separate `qwen-asr` package in this environment, as it pins Transformers 4.57.6. Qwen's package metadata lists Python support through 3.13, so running this integration on Python 3.15 is not officially certified.

Speech recognition and synthesis run locally after their model files are downloaded. The web server listens only on `127.0.0.1`.
