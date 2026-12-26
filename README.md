# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services loads the default TACTutor chat model and Qwen3-ASR first, then starts OmniVoice to reduce GPU memory spikes during startup. OmniVoice warms up before automatic replies become available. Text chat becomes available when the chat model is ready; microphone input becomes available when the ASR model finishes loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources.

```powershell
# Make sure PyTorch is installed for your CUDA configuration.
py -3.15 -m pip install "transformers>=5.13.0" accelerate
py -3.15 -m pip install -r requirements\ui.txt
```

Run [start_local_services.bat](./start_local_services.bat) from File Explorer or PowerShell to start the ASR service, OmniVoice, and web app in separate windows. The OmniVoice service uses the Python 3.15 environment and model under the sibling `omnivoice-experiment` directory. The ASR service and web app use Python 3.15. Then open http://127.0.0.1:7860. Press Ctrl+C in each window to stop its service.

### OmniVoice TTS backend

OmniVoice is installed into a separate Python environment:

```powershell
uv venv --python 3.15 --system-site-packages ..\omnivoice-experiment\.venv
uv pip install --python ..\omnivoice-experiment\.venv\Scripts\python.exe `
  --default-index https://mirrors.aliyun.com/pypi/simple `
  --extra-index-url https://download.pytorch.org/whl/cu134 `
  omnivoice
```

OmniVoice uses the reference clip at `..\omnivoice-experiment\default_reference.wav` and defaults to 16 diffusion steps. The first run downloads the model from the Hugging Face mirror. Set `OMNIVOICE_NUM_STEPS=32` to use the model's default step count instead.

OmniVoice clones a voice from reference audio rather than offering built-in preset speakers. The UI shows its **Voice** menu only when at least two profiles are available. Add one `.wav` and a matching `.txt` transcript (the exact words spoken in the audio) for each additional voice under `voices\omnivoice`, then restart the services to load and warm those profiles.

```powershell
$env:OMNIVOICE_NUM_STEPS = "16"
.\start_local_services.bat
```

OmniVoice model weights are licensed CC-BY-NC; check the [model card](https://huggingface.co/k2-fsa/OmniVoice) before using them beyond personal testing.

Open http://127.0.0.1:7860. The first launch requires an internet connection to download the chat, ASR, or OmniVoice model files and can take several minutes. The ASR service loads the local Qwen3-ASR-0.6B model during startup through Transformers' native integration, runs a short discarded warm-up inference, and then selects Chinese or English automatically. Its health endpoint is http://127.0.0.1:7862/health. The OmniVoice health endpoint is http://127.0.0.1:7863/health.

Hold **Hold to Speak** and speak into the microphone. Release the button to transcribe and send your message. The browser must have permission to access the microphone. Assistant replies are synthesized locally by OmniVoice with the configured reference voice. The complete audio is returned before playback starts and remains available in the audio player below the message; if automatic playback is blocked, press play there. The web app and local model services listen only on `127.0.0.1`.

For latency diagnosis, each typed or voice turn gets a trace ID. Match it in the browser developer console and the ASR, web app, and OmniVoice service logs to compare audio preparation, ASR, chat tokenization/generation, and TTS inference/encoding times.
