import gc
import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter

import numpy as np
import soundfile
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = PROJECT_ROOT.parent / "omnivoice-experiment"
VOICE_DIR = PROJECT_ROOT / "voices" / "omnivoice"
MODEL_ID = "k2-fsa/OmniVoice"
REFERENCE_TEXT = "希望你以后能够做的比我还好呦。"
WARMUP_TEXT = "你好，这是启动预热测试。"
DEFAULT_REFERENCE_AUDIO = DEFAULT_EXPERIMENT_ROOT / "default_reference.wav"
logger = logging.getLogger(__name__)


def _reference_audio_path():
    return Path(
        os.environ.get(
            "OMNIVOICE_REFERENCE_AUDIO",
            DEFAULT_REFERENCE_AUDIO,
        )
    ).resolve()


def _voice_profiles():
    default_audio = _reference_audio_path()
    profiles = {
        "default": {
            "id": "default",
            "name": "Default reference voice",
            "audio": default_audio,
            "text": REFERENCE_TEXT,
        }
    }

    if not VOICE_DIR.is_dir():
        return profiles

    for audio_path in sorted(VOICE_DIR.glob("*.wav")):
        voice_id = audio_path.stem
        transcript_path = audio_path.with_suffix(".txt")
        if voice_id.casefold() == "default":
            logger.warning("Ignoring reserved OmniVoice profile name: %s", voice_id)
            continue
        if not transcript_path.is_file():
            logger.warning(
                "Ignoring OmniVoice reference %s: matching .txt transcript is missing.",
                audio_path,
            )
            continue
        transcript = transcript_path.read_text(encoding="utf-8").strip()
        if not transcript:
            logger.warning(
                "Ignoring OmniVoice reference %s: transcript is empty.",
                audio_path,
            )
            continue
        profiles[voice_id] = {
            "id": voice_id,
            "name": voice_id.replace("_", " ").replace("-", " ").title(),
            "audio": audio_path.resolve(),
            "text": transcript,
        }
    return profiles


@asynccontextmanager
async def lifespan(_app):
    preload_model()
    yield


app = FastAPI(title="GrowingPEFT OmniVoice", lifespan=lifespan)


class SynthesisRequest(BaseModel):
    text: str
    voice_id: str = "default"


class OmniVoiceSynthesizer:
    def __init__(self):
        self._load_lock = Lock()
        self._generation_lock = Lock()
        self._status_lock = Lock()
        self._voice_profiles = _voice_profiles()
        self._model = None
        self._voice_prompts = {}
        self._sample_rate = None
        self._loading = False
        self._warming_up = False
        self._load_error = None
        self._num_steps = int(os.environ.get("OMNIVOICE_NUM_STEPS", "16"))
        if self._num_steps < 1:
            raise ValueError("OMNIVOICE_NUM_STEPS must be a positive integer.")

    def status(self):
        with self._status_lock:
            loaded = (
                self._model is not None
                and len(self._voice_prompts) == len(self._voice_profiles)
            )
            return {
                "available": True,
                "ready": (
                    loaded
                    and not self._loading
                    and not self._warming_up
                    and self._load_error is None
                ),
                "model_loaded": loaded,
                "loading": self._loading,
                "warming_up": self._warming_up,
                "num_steps": self._num_steps,
                "voices": [
                    {"id": profile["id"], "name": profile["name"]}
                    for profile in self._voice_profiles.values()
                ],
                "error": self._load_error,
            }

    def load(self):
        with self._load_lock:
            if (
                self._model is not None
                and len(self._voice_prompts) == len(self._voice_profiles)
            ):
                return self.status()

            with self._status_lock:
                self._loading = True
                self._warming_up = False
                self._load_error = None

            started_at = perf_counter()
            model = None
            try:
                from omnivoice import OmniVoice

                if torch.cuda.is_available():
                    free_bytes, total_bytes = torch.cuda.mem_get_info()
                    if free_bytes < 4 * 1024**3:
                        raise RuntimeError(
                            "OmniVoice needs at least 4 GiB of free GPU memory; "
                            f"only {free_bytes / 1024**3:.1f} GiB is available."
                        )
                    device = "cuda:0"
                    dtype = torch.float16
                else:
                    device = "cpu"
                    dtype = torch.float32

                model = OmniVoice.from_pretrained(
                    MODEL_ID,
                    device_map=device,
                    dtype=dtype,
                    use_kernels=False,
                )
                voice_prompts = {}
                for voice_id, profile in self._voice_profiles.items():
                    if not profile["audio"].is_file():
                        raise FileNotFoundError(
                            f"OmniVoice reference audio not found for "
                            f"{voice_id}: {profile['audio']}"
                        )
                    voice_prompts[voice_id] = model.create_voice_clone_prompt(
                        ref_audio=str(profile["audio"]),
                        ref_text=profile["text"],
                    )
                with self._status_lock:
                    self._warming_up = True

                model.generate(
                    text=WARMUP_TEXT,
                    voice_clone_prompt=voice_prompts["default"],
                    num_step=self._num_steps,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                sample_rate = model.sampling_rate
            except Exception as error:
                model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                with self._status_lock:
                    self._loading = False
                    self._warming_up = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._model = model
                self._voice_prompts = voice_prompts
                self._sample_rate = sample_rate
                self._loading = False
                self._warming_up = False

            logger.info(
                "OmniVoice loaded and warmed up in %.2fs model=%s steps=%d "
                "sample_rate=%d",
                perf_counter() - started_at,
                MODEL_ID,
                self._num_steps,
                sample_rate,
            )
            return self.status()

    def _generate(self, text, voice_id="default"):
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="Text to synthesize cannot be empty.",
            )
        if voice_id not in self._voice_profiles:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown OmniVoice voice: {voice_id}",
            )

        request_started_at = perf_counter()
        self.load()
        with self._generation_lock:
            lock_acquired_at = perf_counter()
            with self._status_lock:
                model = self._model
                voice_prompt = self._voice_prompts.get(voice_id)
                sample_rate = self._sample_rate
                load_error = self._load_error

            if model is None or voice_prompt is None:
                raise HTTPException(
                    status_code=503,
                    detail=f"OmniVoice is not ready: {load_error or 'model unavailable'}",
                )

            inference_started_at = perf_counter()
            audio = model.generate(
                text=text.strip(),
                voice_clone_prompt=voice_prompt,
                num_step=self._num_steps,
            )[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            inference_ms = (perf_counter() - inference_started_at) * 1000

            samples = np.asarray(audio, dtype=np.float32).reshape(-1)
            samples = np.clip(samples, -1.0, 1.0)
            return (
                samples,
                sample_rate,
                inference_ms,
                (lock_acquired_at - request_started_at) * 1000,
            )

    def synthesize(self, text, trace_id="-", voice_id="default"):
        request_started_at = perf_counter()
        samples, sample_rate, inference_ms, queue_ms = self._generate(
            text,
            voice_id,
        )
        buffer = io.BytesIO()
        encode_started_at = perf_counter()
        soundfile.write(
            buffer,
            samples,
            sample_rate,
            format="WAV",
            subtype="PCM_16",
        )
        audio = buffer.getvalue()
        encode_ms = (perf_counter() - encode_started_at) * 1000
        audio_seconds = len(samples) / sample_rate
        logger.info(
            "TTS trace=%s backend=OmniVoice text_chars=%d audio_s=%.2f "
            "voice=%s steps=%d queue_ms=%.1f inference_ms=%.1f encode_ms=%.1f "
            "total_ms=%.1f rtf=%.3f wav_bytes=%d",
            trace_id,
            len(text.strip()),
            audio_seconds,
            voice_id,
            self._num_steps,
            queue_ms,
            inference_ms,
            encode_ms,
            (perf_counter() - request_started_at) * 1000,
            inference_ms / (audio_seconds * 1000) if audio_seconds else 0,
            len(audio),
        )
        return audio

    def stream(self, text, trace_id="-", voice_id="default"):
        samples, sample_rate, _inference_ms, _queue_ms = self._generate(
            text,
            voice_id,
        )
        pcm = np.round(samples * 32767).astype("<i2", copy=False).tobytes()
        return iter((pcm,)), sample_rate


speech_synthesizer = OmniVoiceSynthesizer()


@app.get("/health")
def health():
    return speech_synthesizer.status()


@app.post("/api/synthesize")
def synthesize(
    request: SynthesisRequest,
    trace_id: str = Header(default="-", alias="X-Trace-ID"),
):
    return Response(
        content=speech_synthesizer.synthesize(
            request.text,
            trace_id,
            request.voice_id,
        ),
        media_type="audio/wav",
    )


@app.post("/api/synthesize/stream")
def synthesize_stream(request: SynthesisRequest):
    chunks, sample_rate = speech_synthesizer.stream(
        request.text,
        voice_id=request.voice_id,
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


def _preload_model():
    try:
        speech_synthesizer.load()
    except Exception:
        logger.exception("Failed to preload OmniVoice.")


def preload_model():
    Thread(
        target=_preload_model,
        name="omnivoice-model-loader",
        daemon=True,
    ).start()


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="127.0.0.1", port=7863)
