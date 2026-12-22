import io
import logging
import wave
from contextlib import asynccontextmanager
from time import perf_counter
from threading import Lock, Thread

import numpy as np
import torch
from fastapi import Body, FastAPI, HTTPException


MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    preload_model()
    yield


app = FastAPI(title="GrowingPEFT Qwen3-ASR", lifespan=lifespan)


def _decode_wav_audio(audio_bytes):
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="No audio was recorded.")

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as audio_file:
            if (
                audio_file.getnchannels() != 1
                or audio_file.getsampwidth() != 2
                or audio_file.getframerate() != 16000
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Invalid audio format. Refresh the page and try again.",
                )
            frame_count = audio_file.getnframes()
            if frame_count == 0:
                raise HTTPException(status_code=400, detail="No audio was recorded.")
            return np.frombuffer(
                audio_file.readframes(frame_count),
                dtype="<i2",
            ).astype(np.float32) / 32768.0
    except (EOFError, wave.Error) as error:
        raise HTTPException(
            status_code=400,
            detail="Invalid audio format. Refresh the page and try again.",
        ) from error


class QwenASRRecognizer:
    def __init__(self):
        self._lock = Lock()
        self._status_lock = Lock()
        self._processor = None
        self._model = None
        self._loading = False
        self._load_error = None

    def status(self):
        with self._status_lock:
            loaded = self._model is not None and self._processor is not None
            return {
                "available": True,
                "ready": True,
                "model_loaded": loaded,
                "loading": self._loading,
                "error": self._load_error,
            }

    def load(self):
        with self._lock:
            if self._processor is not None and self._model is not None:
                return self.status()

            with self._status_lock:
                self._loading = True
                self._load_error = None

            try:
                try:
                    from transformers import AutoModelForMultimodalLM, AutoProcessor
                except ImportError as error:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Qwen3-ASR requires Transformers 5.13.0 or newer "
                            f"with native Qwen3-ASR support: {error}"
                        ),
                    ) from error

                processor = AutoProcessor.from_pretrained(MODEL_ID)
                model = AutoModelForMultimodalLM.from_pretrained(
                    MODEL_ID,
                    device_map="auto",
                    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                    use_kernels=False,
                )
                with self._status_lock:
                    self._processor = processor
                    self._model = model
            except Exception as error:
                with self._status_lock:
                    self._loading = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._loading = False
            return self.status()

    def transcribe(self, audio_bytes):
        samples = _decode_wav_audio(audio_bytes)
        self.load()
        with self._lock:
            started_at = perf_counter()
            inputs = self._processor.apply_transcription_request(audio=samples).to(
                self._model.device,
                self._model.dtype,
            )
            with torch.inference_mode():
                output_ids = self._model.generate(**inputs, max_new_tokens=256)
            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            transcript = self._processor.decode(
                generated_ids,
                return_format="transcription_only",
            )[0].strip()
            elapsed = perf_counter() - started_at
            logger.info(
                "ASR transcription: %.1fs audio in %.2fs",
                len(samples) / 16000,
                elapsed,
            )
            return transcript


speech_recognizer = QwenASRRecognizer()


@app.get("/health")
def health():
    return speech_recognizer.status()


@app.post("/api/transcribe")
def transcribe(audio: bytes = Body(..., media_type="audio/wav")):
    return {"text": speech_recognizer.transcribe(audio)}


def _preload_model():
    try:
        speech_recognizer.load()
    except Exception:
        logger.exception("Failed to preload the Qwen3-ASR model.")


def preload_model():
    Thread(target=_preload_model, name="asr-model-loader", daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7862)
