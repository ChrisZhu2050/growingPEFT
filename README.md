# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services automatically begins loading the default TACTutor chat model and Qwen3-ASR. Text chat becomes available when the chat model is ready; microphone input becomes available when the ASR model finishes loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements-ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service and web app in separate windows. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service. The ASR service and web app use Python 3.15.

Open http://127.0.0.1:7860. The first launch requires an internet connection to download the model files and can take several minutes. The ASR service loads the local Qwen3-ASR-0.6B model during startup through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. The ASR model runs locally after its model files are downloaded. The web app and ASR service listen only on `127.0.0.1`.
