import gc
import io
import json
import logging
import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from contextlib import asynccontextmanager, contextmanager
from time import perf_counter
from threading import Lock, RLock, Thread
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

import torch
import psutil
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

from services.base_options import MODELS, SYSTEM_PROMPT, render
from services import training_db
from services.training_api import router as training_router
from services.training_workflow import router as workflow_router


WEB_DIR = Path(__file__).parent / "web"
TRAIN_DATA_DB = Path(__file__).parent / "data" / "Train_Data.db"
logger = logging.getLogger(__name__)
VISION_MODEL_KEY = "qwen-vl"
VISION_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
VISION_MODEL_PATH = Path(__file__).parent / "data" / "models" / "Qwen3-VL-4B-Instruct"
OCR_MAX_NEW_TOKENS = 1536


def init_train_data_db():
    training_db.initialize()


@contextmanager
def config_connection():
    with training_db.connect() as connection:
        yield connection


def _trace_id_or_default(trace_id):
    return trace_id if isinstance(trace_id, str) and trace_id else "-"


def _available_gpu_memory(device):
    free, _ = torch.cuda.mem_get_info(device)
    if os.name != "nt":
        return free
    try:
        uuid = str(torch.cuda.get_device_properties(device).uuid)
        if not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        result = subprocess.run(
            ["nvidia-smi", f"--id={uuid}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=5,
        )
        return min(free, int(result.stdout.strip()) * 1024 ** 2)
    except (AttributeError, OSError, subprocess.SubprocessError, ValueError) as error:
        logger.warning("Could not verify available GPU memory; using CPU for the vision model: %s", error)
        return 0


@asynccontextmanager
async def lifespan(_app):
    init_train_data_db()
    preload_default_model()
    yield


app = FastAPI(title="GrowingPEFT Tutor", lifespan=lifespan)
app.include_router(training_router)
app.include_router(workflow_router)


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
        self._processor = None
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
        if model_key not in MODELS and model_key != VISION_MODEL_KEY:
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
            try:
                processor = None
                if model_key == VISION_MODEL_KEY:
                    model_source = (
                        str(VISION_MODEL_PATH) if all((VISION_MODEL_PATH / name).is_file() for name in (
                            "config.json", "model.safetensors.index.json",
                            "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                        )) else VISION_MODEL_ID
                    )
                    processor = AutoProcessor.from_pretrained(
                        model_source, size={"shortest_edge": 65536, "longest_edge": 2097152},
                    )
                    tokenizer = processor.tokenizer
                    gib = 1024 ** 3
                    memory: dict[int | str, int] = {"cpu": max(1, psutil.virtual_memory().available - 2 * gib)}
                    if torch.cuda.is_available():
                        device = torch.cuda.current_device()
                        free_gpu = _available_gpu_memory(device)
                        if free_gpu > 4 * gib:
                            memory[device] = free_gpu - 3 * gib
                    model = Qwen3VLForConditionalGeneration.from_pretrained(
                        model_source, dtype=torch.bfloat16, device_map="auto",
                        max_memory=memory, use_kernels=False,
                    )
                else:
                    model_id = MODELS[model_key]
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
                self._processor = processor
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
        self._processor = None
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

    def analyze_question(self, prompt):
        if not self._lock.acquire(blocking=False):
            raise HTTPException(429, "The local model is busy. Wait for the current task to finish.")
        try:
            if (self._model is None or self._tokenizer is None or self._processor is None
                    or self._model_key != VISION_MODEL_KEY):
                raise HTTPException(409, "Load Qwen3-VL-4B to analyze questions.")
            try:
                rendered = render(self._tokenizer, [{"role": "user", "content": prompt}], enable_thinking=False)
                encoded = self._tokenizer(rendered, return_tensors="pt").to(self._model.device)
                with torch.inference_mode():
                    output = self._model.generate(
                        **encoded, max_new_tokens=512, do_sample=False,
                        pad_token_id=self._tokenizer.eos_token_id,
                    )
                generated = output[0][encoded.input_ids.shape[1]:]
                if len(generated) >= 512:
                    raise HTTPException(502, "The model's analysis was truncated. Please retry.")
                return self._tokenizer.decode(generated, skip_special_tokens=True).strip()
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                raise HTTPException(503, "Not enough GPU memory for question analysis. Stop other models and retry.") from error
            except (RuntimeError, ValueError) as error:
                logger.exception("Local question analysis failed.")
                raise HTTPException(502, "Local question analysis failed. Check the web service logs.") from error
        finally:
            self._lock.release()

    def recognize_question(self, image_data):
        if not self._lock.acquire(blocking=False):
            raise HTTPException(429, "The local model is busy. Wait for the current task to finish.")
        try:
            if (self._model is None or self._tokenizer is None or self._processor is None
                    or self._model_key != VISION_MODEL_KEY):
                raise HTTPException(409, "Load Qwen3-VL-4B to recognize question images.")
            try:
                with Image.open(io.BytesIO(image_data)) as image:
                    if image.width * image.height > 25_000_000:
                        raise HTTPException(400, "Image exceeds the 25 megapixel limit. Resize it and try again.")
                    photograph = ImageOps.exif_transpose(image).convert("RGB")
            except Image.DecompressionBombError as error:
                raise HTTPException(400, "Image exceeds the 25 megapixel limit. Resize it and try again.") from error
            except (UnidentifiedImageError, OSError) as error:
                raise HTTPException(400, "Could not read the image. Upload a valid image and try again.") from error

            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": photograph},
                    {"type": "text", "text": (
                        "Transcribe every printed question and all printed answer options in this image, "
                        "in their original order. Ignore handwritten notes, circles and student markings "
                        "where you can distinguish them from print. Preserve the wording and numbering. "
                        "Mark unreadable text as [unclear]; do not guess, solve the questions, or add explanations. "
                        "Output only the transcription."
                    )},
                ],
            }]
            try:
                encoded = self._processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt",
                ).to(self._model.device)
                with torch.inference_mode():
                    output = self._model.generate(
                        **encoded, max_new_tokens=OCR_MAX_NEW_TOKENS, do_sample=False,
                        pad_token_id=self._tokenizer.eos_token_id,
                    )
                generated = output[0][encoded.input_ids.shape[1]:]
                text = self._processor.batch_decode(
                    [generated], skip_special_tokens=True, clean_up_tokenization_spaces=False,
                )[0].strip()
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                raise HTTPException(503, "Not enough GPU memory for image recognition. Stop other models and retry.") from error
            except (RuntimeError, ValueError) as error:
                logger.exception("Local vision-model recognition failed.")
                raise HTTPException(502, "Local image recognition failed. Check the web service logs.") from error
            return {"text": text, "lines": [], "truncated": len(generated) >= OCR_MAX_NEW_TOKENS}
        finally:
            self._lock.release()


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
app.state.ocr_runtime = runtime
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
        runtime.start(VISION_MODEL_KEY)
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


@app.get("/training.js")
def training_script():
    return FileResponse(WEB_DIR / "training.js", media_type="application/javascript")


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
    with config_connection() as connection:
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
        with config_connection() as connection:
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
    with config_connection() as connection:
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
    with config_connection() as connection:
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
