import gc
import json
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from time import perf_counter
from threading import Lock, RLock, Thread
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.request import Request as UrlRequest, urlopen

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from base_options import MODELS, SYSTEM_PROMPT, render


WEB_DIR = Path(__file__).parent / "web"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    preload_default_model()
    yield


app = FastAPI(title="GrowingPEFT Tutor", lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class StartRequest(BaseModel):
    model_key: str


class SynthesisRequest(BaseModel):
    text: str
    language: Literal["Auto", "Chinese", "English"] = "Auto"
    speaker: Literal[
        "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden"
    ] = "Serena"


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

    def generate(self, history):
        with self._lock:
            if self._model is None or self._tokenizer is None:
                raise HTTPException(status_code=409, detail="Start the model first.")
            if not history or history[-1].role != "user":
                raise HTTPException(status_code=400, detail="Send a user message first.")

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
            encoded = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            started_at = perf_counter()
            with torch.inference_mode():
                output = self._model.generate(
                    **encoded,
                    max_new_tokens=192,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            generated = output[0][encoded.input_ids.shape[1]:]
            elapsed = perf_counter() - started_at
            token_count = generated.shape[0]
            logger.info(
                "Chat generation: %d tokens in %.2fs (%.1f tokens/s)",
                token_count,
                elapsed,
                token_count / elapsed if elapsed else 0,
            )
            return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class LocalSpeechSynthesizer:
    SERVICE_URL = "http://127.0.0.1:7861/api/synthesize"

    def synthesize(self, text, language, speaker):
        payload = json.dumps({
            "text": text,
            "language": language,
            "speaker": speaker,
        }).encode("utf-8")
        request = UrlRequest(
            self.SERVICE_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            return urlopen(request, timeout=600)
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
                detail=(
                    "The local TTS service is unavailable. "
                    "Start it with start_local_services.bat."
                ),
            ) from error


class LocalSpeechRecognizer:
    SERVICE_URL = "http://127.0.0.1:7862/api/transcribe"

    def transcribe(self, audio_bytes):
        request = UrlRequest(
            self.SERVICE_URL,
            data=audio_bytes,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=600) as response:
                return json.loads(response.read())["text"]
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
        "tts": _service_status("http://127.0.0.1:7861/health"),
    }
    return result


@app.post("/api/model/start")
def start_model(request: StartRequest):
    return runtime.start(request.model_key)


@app.post("/api/model/stop")
def stop_model():
    return runtime.stop()


@app.post("/api/chat")
def chat(request: ChatRequest):
    return {"reply": runtime.generate(request.messages)}


@app.post("/api/transcribe")
def transcribe(audio: UploadFile = File(...)):
    try:
        audio_bytes = audio.file.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="No audio was recorded.")
        return {"text": speech_recognizer.transcribe(audio_bytes)}
    finally:
        audio.file.close()


@app.post("/api/synthesize")
def synthesize(request: SynthesisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text to speak cannot be empty.")
    if len(request.text) > 4000:
        raise HTTPException(status_code=413, detail="Text to speak is too long.")

    audio = speech_synthesizer.synthesize(
        request.text.strip(),
        request.language,
        request.speaker,
    )

    def stream_audio():
        try:
            while True:
                chunk = audio.read1(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            audio.close()

    return StreamingResponse(
        stream_audio(),
        media_type=audio.headers.get_content_type(),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7860)
