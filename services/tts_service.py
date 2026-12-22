import io
import logging
import wave
from contextlib import asynccontextmanager
from time import perf_counter
from threading import Lock, Thread
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    preload_model()
    yield


app = FastAPI(title="GrowingPEFT Qwen3-TTS", lifespan=lifespan)


class SynthesisRequest(BaseModel):
    text: str
    language: Literal["Auto", "Chinese", "English"] = "Auto"
    speaker: Literal[
        "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden"
    ] = "Serena"


class LocalSpeechSynthesizer:
    def __init__(self):
        self._lock = Lock()
        self._status_lock = Lock()
        self._model = None
        self._loading = False
        self._load_error = None

    def status(self):
        with self._status_lock:
            loaded = self._model is not None
            return {
                "available": True,
                "ready": True,
                "model_loaded": loaded,
                "loading": self._loading,
                "error": self._load_error,
            }

    def load(self):
        with self._lock:
            if self._model is not None:
                return self.status()

            with self._status_lock:
                if self._load_error is not None:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Qwen3-TTS failed to load at startup. "
                            f"Restart the TTS service to retry: {self._load_error}"
                        ),
                    )
                self._loading = True

            try:
                try:
                    from qwen_tts import Qwen3TTSModel
                except ImportError as error:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Qwen3-TTS runtime dependencies are unavailable: {error}",
                    ) from error

                model_path = _resolve_model_path()
                use_cuda = torch.cuda.is_available()
                model = Qwen3TTSModel.from_pretrained(
                    model_path,
                    device_map="cuda:0" if use_cuda else "cpu",
                    dtype=torch.bfloat16 if use_cuda else torch.float32,
                )

            except Exception as error:
                with self._status_lock:
                    self._loading = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._model = model
                self._loading = False
            return self.status()

    def synthesize(self, text, language, speaker):
        self.load()
        with self._lock:
            started_at = perf_counter()
            samples, sample_rate = self._model.generate_custom_voice(
                text=text,
                language=language,
                speaker=speaker,
            )
            elapsed = perf_counter() - started_at
            audio_duration = len(samples[0]) / sample_rate
            logger.info(
                "TTS generation: %.1fs audio in %.2fs",
                audio_duration,
                elapsed,
            )

        pcm = np.clip(samples[0], -1.0, 1.0)
        pcm = (pcm * 32767).astype("<i2")
        audio_buffer = io.BytesIO()
        with wave.open(audio_buffer, "wb") as audio_file:
            audio_file.setnchannels(1)
            audio_file.setsampwidth(2)
            audio_file.setframerate(sample_rate)
            audio_file.writeframes(pcm.tobytes())
        audio_buffer.seek(0)
        return audio_buffer


def _resolve_model_path():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except LocalEntryNotFoundError:
        return snapshot_download(MODEL_ID)


speech_synthesizer = LocalSpeechSynthesizer()


@app.get("/health")
def health():
    return speech_synthesizer.status()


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
    return StreamingResponse(audio, media_type="audio/wav")


def _preload_model():
    try:
        speech_synthesizer.load()
    except Exception:
        logger.exception("Failed to preload the Qwen3-TTS model.")


def preload_model():
    Thread(target=_preload_model, name="tts-model-loader", daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    uvicorn.run(app, host="127.0.0.1", port=7861)
