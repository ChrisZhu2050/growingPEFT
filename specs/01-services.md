# 01 - Services

| Service | Address | File | Function |
|---|---|---|---|
| Chat / API | `127.0.0.1:7860` | [`web_app.py`](../web_app.py) | Serves the web UI, manages chat models, uses the shared Qwen3-VL model for question OCR, and proxies ASR/TTS requests. |
| ASR | `127.0.0.1:7862` | [`services/asr_service.py`](../services/asr_service.py) | Converts uploaded voice recordings into text using a local ASR model. |
| TTS | `127.0.0.1:7863` | [`services/omnivoice_service.py`](../services/omnivoice_service.py) | Converts assistant text into playable WAV audio using OmniVoice. |
