import base64
import io
import json
import logging
import re
import wave
from threading import Lock, Thread
from time import perf_counter
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


EN_MODEL_ID = "hexgrad/Kokoro-82M"
ZH_MODEL_ID = "hexgrad/Kokoro-82M-v1.1-zh"
VOICE_PROFILES = {
    "female": {"en": "af_heart", "zh": "zf_001"},
    "male": {"en": "am_fenrir", "zh": "zm_010"},
}
SENTENCE_SPLIT_PATTERN = r"(?<=[。！？!?；;\n])\s*"

app = FastAPI(title="GrowingPEFT Kokoro TTS")
logger = logging.getLogger(__name__)


class SynthesisRequest(BaseModel):
    text: str
    language: Literal["Auto", "Chinese", "English"] = "Auto"
    voice: Literal["female", "male"] = "female"


def _encode_wav(samples, sample_rate):
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    audio_buffer = io.BytesIO()
    with wave.open(audio_buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(pcm.tobytes())
    return audio_buffer.getvalue()


class KokoroSpeechSynthesizer:
    def __init__(self):
        self._load_lock = Lock()
        self._inference_lock = Lock()
        self._status_lock = Lock()
        self._pipelines = None
        self._loading = False
        self._load_error = None

    def status(self):
        with self._status_lock:
            loaded = self._pipelines is not None
            return {
                "available": True,
                "ready": True,
                "model_loaded": loaded,
                "loading": self._loading,
                "error": self._load_error,
            }

    def load(self):
        with self._load_lock:
            if self._pipelines is not None:
                return self.status()

            with self._status_lock:
                if self._load_error is not None:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "Kokoro failed to load at startup. "
                            f"Restart the TTS service to retry: {self._load_error}"
                        ),
                    )
                self._loading = True

            try:
                from kokoro import KModel, KPipeline

                device = "cuda" if torch.cuda.is_available() else "cpu"
                english_model = KModel(repo_id=EN_MODEL_ID).to(device).eval()
                chinese_model = KModel(repo_id=ZH_MODEL_ID).to(device).eval()
                english_pipeline = KPipeline(
                    lang_code="a",
                    repo_id=EN_MODEL_ID,
                    model=english_model,
                )
                chinese_english_g2p = KPipeline(
                    lang_code="a",
                    repo_id=ZH_MODEL_ID,
                    model=False,
                )

                def english_phonemes(text):
                    result = next(chinese_english_g2p(text), None)
                    return result.phonemes if result else ""

                chinese_pipeline = KPipeline(
                    lang_code="z",
                    repo_id=ZH_MODEL_ID,
                    model=chinese_model,
                    en_callable=english_phonemes,
                )

                for profile in VOICE_PROFILES.values():
                    english_pipeline.load_voice(profile["en"])
                    chinese_pipeline.load_voice(profile["zh"])
                pipelines = {
                    "en": english_pipeline,
                    "zh": chinese_pipeline,
                }
            except Exception as error:
                with self._status_lock:
                    self._loading = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._pipelines = pipelines
                self._loading = False
            return self.status()

    def synthesize_chunks(self, text, language, voice):
        self.load()
        if language == "Auto":
            language = "Chinese" if re.search(r"[\u3400-\u9fff]", text) else "English"
        language_key = "zh" if language == "Chinese" else "en"
        pipeline = self._pipelines[language_key]
        voice_id = VOICE_PROFILES[voice][language_key]

        with self._inference_lock:
            results = iter(pipeline(
                text,
                voice=voice_id,
                split_pattern=SENTENCE_SPLIT_PATTERN,
            ))
            index = 0
            while True:
                started_at = perf_counter()
                try:
                    result = next(results)
                except StopIteration:
                    break
                index += 1
                if result.audio is None:
                    continue
                samples = result.audio.detach().cpu().numpy()
                audio_duration = len(samples) / 24000
                elapsed = perf_counter() - started_at
                logger.info(
                    "Kokoro TTS chunk %d: %.1fs audio generated in %.2fs",
                    index,
                    audio_duration,
                    elapsed,
                )
                yield _encode_wav(samples, 24000)


speech_synthesizer = KokoroSpeechSynthesizer()


@app.get("/health")
def health():
    return speech_synthesizer.status()


@app.post("/api/synthesize")
def synthesize(request: SynthesisRequest):
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text to speak cannot be empty.")
    if len(request.text) > 4000:
        raise HTTPException(status_code=413, detail="Text to speak is too long.")

    def stream_audio():
        for audio_bytes in speech_synthesizer.synthesize_chunks(
            request.text.strip(),
            request.language,
            request.voice,
        ):
            yield json.dumps({
                "audio": base64.b64encode(audio_bytes).decode("ascii"),
            }) + "\n"
        yield '{"done":true}\n'

    return StreamingResponse(stream_audio(), media_type="application/x-ndjson")


def _preload_model():
    try:
        speech_synthesizer.load()
    except Exception:
        logger.exception("Failed to preload Kokoro TTS models.")


@app.on_event("startup")
def preload_model():
    Thread(target=_preload_model, name="kokoro-model-loader", daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7861)
