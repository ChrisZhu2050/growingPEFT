import gc
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager
from time import perf_counter
from threading import Lock, RLock, Thread
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

import torch
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from services.base_options import MODELS, SYSTEM_PROMPT, render


WEB_DIR = Path(__file__).parent / "web"
TRAIN_DATA_DB = Path(__file__).parent / "data" / "Train_Data.db"
logger = logging.getLogger(__name__)


def init_train_data_db():
    TRAIN_DATA_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(TRAIN_DATA_DB) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS config (
                provider TEXT PRIMARY KEY,
                license_key TEXT NOT NULL,
                base_url TEXT NOT NULL,
                model TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )


def _trace_id_or_default(trace_id):
    return trace_id if isinstance(trace_id, str) and trace_id else "-"


@asynccontextmanager
async def lifespan(_app):
    init_train_data_db()
    preload_default_model()
    yield


app = FastAPI(title="GrowingPEFT Tutor", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class SpeechSynthesisRequest(BaseModel):
    text: str
    voice_id: str | None = None


class StartRequest(BaseModel):
    model_key: str


class LLMConfigRequest(BaseModel):
    provider: str
    license_key: str | None = None
    base_url: str
    model: str | None = None


class ModelRuntime:
    def __init__(self):
        self._lock = RLock()
        self._status_lock = Lock()
        self._model = None
        self._tokenizer = None
        self._model_key = None
        self._loading = True
        self._load_error = None

    def status(self):
        with self._status_lock:
            return {
                "loaded": self._model is not None and self._tokenizer is not None,
                "loading": self._loading,
                "model_key": self._model_key,
                "error": self._load_error,
            }

    def start(self, model_key):
        if model_key not in MODELS:
            raise HTTPException(status_code=400, detail="Unknown model name.")

        with self._lock:
            if self._model is not None and self._model_key == model_key:
                return self.status()

            with self._status_lock:
                self._loading = True
                self._load_error = None

            self._unload()
            with self._status_lock:
                self._model_key = model_key
            model_id = MODELS[model_key]
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_id)
                if tokenizer.chat_template is None:
                    tokenizer = AutoTokenizer.from_pretrained(MODELS["qwen"])

                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                    device_map="auto",
                    use_kernels=False,
                )
            except Exception as error:
                with self._status_lock:
                    self._loading = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._tokenizer = tokenizer
                self._model = model
                self._loading = False
            return self.status()

    def stop(self):
        with self._lock:
            self._unload()
            with self._status_lock:
                self._loading = False
                self._load_error = None
            return self.status()

    def _unload(self):
        self._model = None
        self._tokenizer = None
        self._model_key = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def generate(self, history, trace_id="-"):
        request_started_at = perf_counter()
        with self._lock:
            lock_acquired_at = perf_counter()
            if self._model is None or self._tokenizer is None:
                raise HTTPException(status_code=409, detail="Start the model first.")
            if not history or history[-1].role != "user":
                raise HTTPException(status_code=400, detail="Send a user message first.")

            render_started_at = perf_counter()
            messages = [{
                "role": "system",
                "content": (
                    SYSTEM_PROMPT
                    + "\nRespond in Chinese unless the student asks otherwise."
                    + " Keep replies concise, ideally 1–3 sentences; expand only when "
                    "the student needs an explanation."
                ),
            }]
            messages.extend(
                {"role": message.role, "content": message.content}
                for message in history
            )
            prompt = render(self._tokenizer, messages, enable_thinking=False)
            render_ms = (perf_counter() - render_started_at) * 1000

            tokenize_started_at = perf_counter()
            encoded = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            tokenize_ms = (perf_counter() - tokenize_started_at) * 1000

            generation_started_at = perf_counter()
            with torch.inference_mode():
                output = self._model.generate(
                    **encoded,
                    max_new_tokens=192,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            generation_ms = (perf_counter() - generation_started_at) * 1000

            decode_started_at = perf_counter()
            generated = output[0][encoded.input_ids.shape[1]:]
            reply = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            decode_ms = (perf_counter() - decode_started_at) * 1000
            token_count = generated.shape[0]
            logger.info(
                "Chat trace=%s history_messages=%d prompt_tokens=%d output_tokens=%d "
                "queue_ms=%.1f render_ms=%.1f tokenize_ms=%.1f generate_ms=%.1f "
                "decode_ms=%.1f total_ms=%.1f tokens_per_second=%.1f",
                trace_id,
                len(history),
                encoded.input_ids.shape[1],
                token_count,
                (lock_acquired_at - request_started_at) * 1000,
                render_ms,
                tokenize_ms,
                generation_ms,
                decode_ms,
                (perf_counter() - request_started_at) * 1000,
                token_count / (generation_ms / 1000) if generation_ms else 0,
            )
            return reply


class LocalSpeechRecognizer:
    SERVICE_URL = "http://127.0.0.1:7862/api/transcribe"

    def transcribe(self, audio_bytes, trace_id=None):
        started_at = perf_counter()
        headers = {"Content-Type": "audio/wav"}
        if trace_id:
            headers["X-Trace-ID"] = trace_id
        request = UrlRequest(
            self.SERVICE_URL,
            data=audio_bytes,
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=600) as response:
                transcript = json.loads(response.read())["text"]
            logger.info(
                "ASR proxy trace=%s wav_bytes=%d elapsed_ms=%.1f",
                trace_id or "-",
                len(audio_bytes),
                (perf_counter() - started_at) * 1000,
            )
            return transcript
        except HTTPError as error:
            body = error.read()
            try:
                detail = json.loads(body).get("detail", body.decode("utf-8"))
            except (json.JSONDecodeError, AttributeError):
                detail = body.decode("utf-8", errors="replace")
            raise HTTPException(status_code=error.code, detail=detail) from error
        except (TimeoutError, URLError) as error:
            raise HTTPException(
                status_code=503,
                detail="The local Qwen3-ASR service is unavailable. Start services/asr_service.py.",
            ) from error


class LocalSpeechSynthesizer:
    SERVICE_URL = "http://127.0.0.1:7863/api/synthesize"
    STREAM_SERVICE_URL = "http://127.0.0.1:7863/api/synthesize/stream"

    def synthesize(self, text, trace_id=None, voice_id=None):
        started_at = perf_counter()
        headers = {"Content-Type": "application/json"}
        if trace_id:
            headers["X-Trace-ID"] = trace_id
        payload = {"text": text}
        if voice_id:
            payload["voice_id"] = voice_id
        request = UrlRequest(
            self.SERVICE_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=180) as response:
                audio = response.read()
            logger.info(
                "TTS proxy trace=%s text_chars=%d wav_bytes=%d elapsed_ms=%.1f",
                trace_id or "-",
                len(text),
                len(audio),
                (perf_counter() - started_at) * 1000,
            )
            return audio
        except HTTPError as error:
            body = error.read()
            try:
                detail = json.loads(body).get("detail", body.decode("utf-8"))
            except (json.JSONDecodeError, AttributeError):
                detail = body.decode("utf-8", errors="replace")
            raise HTTPException(status_code=error.code, detail=detail) from error
        except (TimeoutError, URLError) as error:
            raise HTTPException(
                status_code=503,
                detail="The selected local TTS service is unavailable. Start it with start_local_services.bat.",
            ) from error

    def stream(self, text, voice_id=None):
        payload = {"text": text}
        if voice_id:
            payload["voice_id"] = voice_id
        request = UrlRequest(
            self.STREAM_SERVICE_URL,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            response = urlopen(request, timeout=180)
        except HTTPError as error:
            body = error.read()
            try:
                detail = json.loads(body).get("detail", body.decode("utf-8"))
            except (json.JSONDecodeError, AttributeError):
                detail = body.decode("utf-8", errors="replace")
            raise HTTPException(status_code=error.code, detail=detail) from error
        except (TimeoutError, URLError) as error:
            raise HTTPException(
                status_code=503,
                detail="The selected local TTS service is unavailable. Start it with start_local_services.bat.",
            ) from error

        sample_rate = response.headers.get("X-Audio-Sample-Rate", "24000")

        def iter_chunks():
            try:
                with response:
                    read_chunk = getattr(response, "read1", response.read)
                    while True:
                        chunk = read_chunk(8192)
                        if not chunk:
                            break
                        yield chunk
            except (TimeoutError, URLError) as error:
                raise HTTPException(
                    status_code=503,
                    detail="The local TTS audio stream was interrupted.",
                ) from error

        return iter_chunks(), sample_rate


runtime = ModelRuntime()
speech_recognizer = LocalSpeechRecognizer()
speech_synthesizer = LocalSpeechSynthesizer()


def _service_status(url):
    try:
        with urlopen(url, timeout=0.25) as response:
            result = json.loads(response.read())
            result["available"] = True
            return result
    except (HTTPError, TimeoutError, URLError) as error:
        return {
            "available": False,
            "ready": False,
            "model_loaded": False,
            "loading": False,
            "error": str(error),
        }


def _preload_default_model():
    try:
        runtime.start("tact")
    except Exception:
        logger.exception("Failed to preload the default chat model.")


def preload_default_model():
    Thread(
        target=_preload_default_model,
        name="chat-model-loader",
        daemon=True,
    ).start()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status():
    result = runtime.status()
    result["speech"] = {
        "asr": _service_status("http://127.0.0.1:7862/health"),
        "tts": _service_status("http://127.0.0.1:7863/health"),
    }
    return result


@app.get("/api/configs")
def list_llm_configs():
    init_train_data_db()
    with sqlite3.connect(TRAIN_DATA_DB) as connection:
        rows = connection.execute(
            """
            SELECT provider, base_url, model, updated_at
            FROM config
            ORDER BY provider
            """
        ).fetchall()
    return [
        {
            "provider": provider,
            "base_url": base_url,
            "model": model,
            "updated_at": updated_at,
        }
        for provider, base_url, model, updated_at in rows
    ]


@app.post("/api/configs")
def create_llm_config(request: LLMConfigRequest):
    provider = request.provider.strip()
    base_url = request.base_url.strip()
    license_key = request.license_key.strip() if request.license_key else ""
    if not provider or not base_url or not license_key:
        raise HTTPException(status_code=400, detail="Provider, license key, and base URL are required.")

    init_train_data_db()
    updated_at = datetime.now(timezone.utc).isoformat()
    try:
        with sqlite3.connect(TRAIN_DATA_DB) as connection:
            connection.execute(
                """
                INSERT INTO config (provider, license_key, base_url, model, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (provider, license_key, base_url, request.model.strip() if request.model else None, updated_at),
            )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="A configuration for this provider already exists.")
    return {"provider": provider, "base_url": base_url, "model": request.model, "updated_at": updated_at}


@app.put("/api/configs/{provider}")
def update_llm_config(provider: str, request: LLMConfigRequest):
    provider = provider.strip()
    base_url = request.base_url.strip()
    if not provider or not base_url:
        raise HTTPException(status_code=400, detail="Provider and base URL are required.")

    init_train_data_db()
    updated_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(TRAIN_DATA_DB) as connection:
        existing = connection.execute(
            "SELECT 1 FROM config WHERE provider = ?",
            (provider,),
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Configuration not found.")
        if request.license_key:
            connection.execute(
                """
                UPDATE config
                SET license_key = ?, base_url = ?, model = ?, updated_at = ?
                WHERE provider = ?
                """,
                (request.license_key.strip(), base_url, request.model.strip() if request.model else None, updated_at, provider),
            )
        else:
            connection.execute(
                """
                UPDATE config
                SET base_url = ?, model = ?, updated_at = ?
                WHERE provider = ?
                """,
                (base_url, request.model.strip() if request.model else None, updated_at, provider),
            )
    return {"provider": provider, "base_url": base_url, "model": request.model, "updated_at": updated_at}


@app.delete("/api/configs/{provider}")
def delete_llm_config(provider: str):
    init_train_data_db()
    with sqlite3.connect(TRAIN_DATA_DB) as connection:
        cursor = connection.execute("DELETE FROM config WHERE provider = ?", (provider.strip(),))
    if cursor.rowcount == 0:
        raise HTTPException(status_code=404, detail="Configuration not found.")
    return {"deleted": True, "provider": provider}


@app.post("/api/model/start")
def start_model(request: StartRequest):
    return runtime.start(request.model_key)


@app.post("/api/model/stop")
def stop_model():
    return runtime.stop()


@app.post("/api/chat")
def chat(
    request: ChatRequest,
    trace_id: str = Header(default="-", alias="X-Trace-ID"),
):
    return {
        "reply": runtime.generate(
            request.messages,
            _trace_id_or_default(trace_id),
        )
    }


@app.post("/api/transcribe")
def transcribe(
    audio: UploadFile = File(...),
    trace_id: str = Header(default="-", alias="X-Trace-ID"),
):
    trace_id = _trace_id_or_default(trace_id)
    started_at = perf_counter()
    try:
        audio_read_started_at = perf_counter()
        audio_bytes = audio.file.read()
        audio_read_ms = (perf_counter() - audio_read_started_at) * 1000
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="No audio was recorded.")
        transcript = speech_recognizer.transcribe(audio_bytes, trace_id)
        logger.info(
            "ASR web trace=%s upload_read_ms=%.1f total_ms=%.1f",
            trace_id,
            audio_read_ms,
            (perf_counter() - started_at) * 1000,
        )
        return {"text": transcript}
    finally:
        audio.file.close()


@app.post("/api/synthesize")
def synthesize_speech(
    request: SpeechSynthesisRequest,
    trace_id: str = Header(default="-", alias="X-Trace-ID"),
):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text to synthesize cannot be empty.")
    return Response(
        content=speech_synthesizer.synthesize(
            request.text,
            _trace_id_or_default(trace_id),
            request.voice_id,
        ),
        media_type="audio/wav",
    )


@app.post("/api/synthesize/stream")
def synthesize_speech_stream(request: SpeechSynthesisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text to synthesize cannot be empty.")
    chunks, sample_rate = speech_synthesizer.stream(
        request.text,
        request.voice_id,
    )
    return StreamingResponse(
        chunks,
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Audio-Sample-Rate": str(sample_rate),
            "X-Audio-Format": "pcm_s16le",
        },
    )


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=7860)
