# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services loads the default TACTutor chat model and Qwen3-ASR first, then starts Fun-CosyVoice3 to reduce GPU memory spikes during startup. CosyVoice stays loaded and runs a short warm-up before automatic speech replies become available. Text chat becomes available when the chat model is ready; microphone input becomes available when the ASR model finishes loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements-ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service, CosyVoice service, and web app in separate windows. The CosyVoice service uses the Python 3.10 environment and model under the sibling `cosyvoice-experiment` directory; the ASR service and web app use Python 3.15. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service.

CosyVoice3 can optionally use TensorRT to accelerate its flow decoder. Install the matching CUDA 12 runtime into the CosyVoice environment to enable it:

```powershell
uv pip install --python ..\cosyvoice-experiment\.venv\Scripts\python.exe `
  --index-url https://pypi.org/simple `
  --extra-index-url https://pypi.nvidia.com `
  "tensorrt-cu12==10.13.3.9"
```

The Windows runtime wheel is about 1.5 GB and is served by NVIDIA's package index; common PyPI mirrors checked do not contain this wheel. When enabled, CosyVoice builds and saves a GPU-specific TensorRT engine from the model's existing ONNX file on first startup.

TensorRT is disabled by default. To enable it, set the variable in PowerShell before launching the batch file:

```powershell
$env:COSYVOICE_LOAD_TRT = "1"
.\start_local_services.bat
```

In a five-run comparison on an RTX 5060 Ti, median RTF was 0.560 with TensorRT and 0.542 without it, so it remains opt-in.

CosyVoice only looks for optional WeText assets in the local ModelScope cache; if they are missing, it falls back without contacting ModelScope.

Open http://127.0.0.1:7860. The first launch requires an internet connection to download the chat or ASR model files and can take several minutes. The ASR service loads the local Qwen3-ASR-0.6B model during startup through Transformers' native integration and selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health. The CosyVoice health endpoint is http://127.0.0.1:7863/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Assistant replies are synthesized locally by CosyVoice3 with the bundled reference voice and streamed to the browser for playback as audio chunks arrive; the completed reply remains available in the audio player below the message. If the browser blocks live playback, use that player. The web app and local model services listen only on `127.0.0.1`.
