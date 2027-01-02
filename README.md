# growingPEFT

## Local Voice Chat UI

The UI runs as a local web page. Starting the services loads the default Qwen3-VL-4B chat and image-recognition model and Qwen3-ASR first, then starts OmniVoice to reduce GPU memory spikes during startup. OmniVoice warms up before automatic replies become available. Text chat becomes available when the chat model is ready; microphone input becomes available when the ASR model finishes loading. Use **Load Selected Model** to switch chat models, and **Stop Model** to release the chat model resources. Image recognition requires Qwen3-VL-4B to be loaded and shares that model with chat. The startup script uses the Hugging Face mirror unless `HF_ENDPOINT` is already set; a complete ModelScope download under `data\models\Qwen3-VL-4B-Instruct` is used locally when present. The vision model may use CPU memory if GPU memory is insufficient.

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

## Train Data

The six Train Data tabs use local SQLite files under `data`. Select and review a question, generate dialogue segments with a configured DeepSeek-compatible provider, generate reference responses with a GLM-compatible provider, then review and create base entries. LoRA and GRPO tabs preview, save, and download records from selected base entries. Configure provider URLs, models, and API keys in **Configure → LLM License** before generating; requests are sent only when generation is initiated.

Use **Tool → Local OCR** to recognize question images and copy the reviewed text into **Train Data → Question Import**. Images are processed locally by the loaded Qwen3-VL-4B model; no separate OCR model is started. Chat and image recognition share one model and cannot run simultaneously. The model attempts to omit handwriting, but may misread, omit, or invent text; review all text, question, answer, and explanation against the original before saving.

Use **Tool → Question Analysis** to select a section and classify a pasted question using the same local model. It selects from question types and learning points in the database; learning-point categories are `Listening`, `Reading`, and `grammar` (or `Language Form and Meaning`) for their respective sections. Include the options and any needed passage or transcript, and review the suggested type, directly tested points, and correct answer before using them.

For dialogue synthesis, provide a confirmed 42- or 45-component roster, an error library matching the selected question's primary knowledge point, sampling weights, and the mastery change for a correctly completed item. Review generated content; structural validation does not guarantee its teaching quality or factual correctness.

### Database protection

The application uses SQLCipher for both SQLite files, including provider API keys. SQLCipher runs in a separate Python 3.10 environment because the main Python 3.15 runtime does not have a compatible SQLCipher wheel:

```powershell
uv venv --python 3.10 .venv-db
uv pip install --python .venv-db\Scripts\python.exe `
  --default-index https://mirrors.aliyun.com/pypi/simple `
  -r requirements\database.txt
```

For a new installation, set the database password once and protect it for the current Windows user with DPAPI. Stop all applications using the databases before migrating existing plaintext files.

```powershell
$secret = Read-Host "Database password" -AsSecureString
$env:GROWINGPEFT_DB_PASSWORD = [System.Net.NetworkCredential]::new("", $secret).Password
python -m services.database_key remember
python -m services.migrate_databases
Remove-Item Env:\GROWINGPEFT_DB_PASSWORD
```

Migration checks the encrypted copies and retains original files as `.plaintext-backup` under `data`. **Those backups are not encrypted**; after verifying the migration, protect or remove them manually. Keep the password in a secure location: the DPAPI-protected key file can only be opened by the same Windows account, and a different account or machine needs the password via `GROWINGPEFT_DB_PASSWORD`.

SQLite has no administrator account. The password encrypts the database files; it does not add a separate web-app login. The web app automatically unlocks them for the Windows account that stored the DPAPI key, so restrict access to that account and run the local web app only on a trusted machine.
