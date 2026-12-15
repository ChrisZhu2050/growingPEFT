# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. The model is not loaded when the web server starts. Click **Start Model** in the page to load it; **Stop Model** releases the model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
pip install transformers accelerate
pip install -r requirements-ui.txt
python web_app.py
```

Open http://127.0.0.1:7860. The first launch of an LLM or the first speech transcription requires an internet connection to download the model files. After the download, speech recognition runs locally on the CPU using the Transformers Whisper `base` model.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Replies are read aloud automatically by the browser by default; you can also click **Read Aloud** on an individual reply. Install a Chinese voice in Windows for Chinese speech output.

Speech recognition and speech output run locally. The web server listens only on `127.0.0.1`.
