import io
import logging
import os
import sys
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from threading import Lock, Thread
from time import perf_counter

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENT_ROOT = PROJECT_ROOT.parent / "cosyvoice-experiment"
MODEL_NAME = "Fun-CosyVoice3-0.5B-2512"
_ZERO_SHOT_SPK_ID = "growingpeft-default-prompt"
PROMPT_TEXT = (
    "You are a helpful assistant.<|endofprompt|>"
    "\u5e0c\u671b\u4f60\u4ee5\u540e\u80fd\u591f\u505a\u7684\u6bd4\u6211\u8fd8\u597d\u5466\u3002"
)
WARMUP_TEXT = (
    "\u8fd9\u662f\u7528\u4e8e\u542f\u52a8\u9884\u70ed\u7684\u672c\u5730\u8bed\u97f3\u5408\u6210\u6d4b\u8bd5\uff0c"
    "\u5b8c\u6210\u540e\u4f1a\u4e22\u5f03\u8fd9\u6bb5\u97f3\u9891\u5e76\u8ba9\u6a21\u578b\u4fdd\u6301\u5c31\u7eea\u3002"
)
logger = logging.getLogger(__name__)


def _tensorrt_enabled():
    return os.environ.get("COSYVOICE_LOAD_TRT", "0").strip() == "1"


@contextmanager
def _local_wetext_cache(wetext_module=None):
    if wetext_module is None:
        try:
            import wetext.wetext as wetext_module
        except ImportError:
            yield
            return

    snapshot_download = wetext_module.snapshot_download

    def download_cached(*args, **kwargs):
        kwargs["local_files_only"] = True
        return snapshot_download(*args, **kwargs)

    wetext_module.snapshot_download = download_cached
    try:
        yield
    finally:
        wetext_module.snapshot_download = snapshot_download


@asynccontextmanager
async def lifespan(_app):
    preload_model()
    yield


app = FastAPI(title="GrowingPEFT CosyVoice3", lifespan=lifespan)


class SynthesisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class CosyVoiceSynthesizer:
    def __init__(self):
        self._load_lock = Lock()
        self._generation_lock = Lock()
        self._status_lock = Lock()
        self._model = None
        self._soundfile = None
        self._torch = None
        self._loading = False
        self._warming_up = False
        self._load_error = None

    def status(self):
        with self._status_lock:
            loaded = self._model is not None
            return {
                "ready": loaded and not self._loading and self._load_error is None,
                "model_loaded": loaded,
                "loading": self._loading,
                "warming_up": self._warming_up,
                "error": self._load_error,
            }

    def load(self):
        with self._load_lock:
            if self._model is not None:
                return self.status()

            with self._status_lock:
                self._loading = True
                self._warming_up = False
                self._load_error = None

            started_at = perf_counter()
            try:
                model, soundfile, torch = self._initialize_model()
                model.add_zero_shot_spk(
                    PROMPT_TEXT,
                    str(self._prompt_wav_path()),
                    _ZERO_SHOT_SPK_ID,
                )
                with self._status_lock:
                    self._warming_up = True

                for _ in model.inference_zero_shot(
                    WARMUP_TEXT,
                    PROMPT_TEXT,
                    str(self._prompt_wav_path()),
                    zero_shot_spk_id=_ZERO_SHOT_SPK_ID,
                    stream=False,
                    text_frontend=False,
                ):
                    pass
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except Exception as error:
                with self._status_lock:
                    self._loading = False
                    self._warming_up = False
                    self._load_error = str(error)
                raise

            with self._status_lock:
                self._model = model
                self._soundfile = soundfile
                self._torch = torch
                self._loading = False
                self._warming_up = False

            logger.info(
                "CosyVoice3 loaded and warmed up in %.2fs",
                perf_counter() - started_at,
            )
            return self.status()

    def synthesize(self, text):
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text to synthesize cannot be empty.")

        with self._generation_lock:
            with self._status_lock:
                model = self._model
                load_error = self._load_error
                loading = self._loading

            if model is None:
                if load_error:
                    detail = f"CosyVoice3 failed to load: {load_error}"
                elif loading:
                    detail = "CosyVoice3 is still loading and warming up."
                else:
                    detail = "CosyVoice3 is not ready."
                raise HTTPException(status_code=503, detail=detail)

            outputs = list(
                model.inference_zero_shot(
                    text.strip(),
                    PROMPT_TEXT,
                    str(self._prompt_wav_path()),
                    zero_shot_spk_id=_ZERO_SHOT_SPK_ID,
                    stream=False,
                    text_frontend=False,
                )
            )
            if not outputs:
                raise RuntimeError("CosyVoice3 returned no audio.")

            speech = self._torch.cat(
                [output["tts_speech"] for output in outputs],
                dim=1,
            ).squeeze(0).numpy()
            buffer = io.BytesIO()
            self._soundfile.write(
                buffer,
                speech,
                model.sample_rate,
                format="WAV",
                subtype="PCM_16",
            )
            return buffer.getvalue()

    def stream(self, text):
        if not text.strip():
            raise HTTPException(status_code=400, detail="Text to synthesize cannot be empty.")

        with self._status_lock:
            model = self._model
            load_error = self._load_error
            loading = self._loading

        if model is None:
            if load_error:
                detail = f"CosyVoice3 failed to load: {load_error}"
            elif loading:
                detail = "CosyVoice3 is still loading and warming up."
            else:
                detail = "CosyVoice3 is not ready."
            raise HTTPException(status_code=503, detail=detail)

        return self._stream_audio(model, text.strip()), model.sample_rate

    def _stream_audio(self, model, text):
        with self._generation_lock:
            started_at = perf_counter()
            first_chunk_at = None
            chunk_count = 0
            try:
                for output in model.inference_zero_shot(
                    text,
                    PROMPT_TEXT,
                    str(self._prompt_wav_path()),
                    zero_shot_spk_id=_ZERO_SHOT_SPK_ID,
                    stream=True,
                    text_frontend=False,
                ):
                    speech = (
                        output["tts_speech"]
                        .squeeze(0)
                        .detach()
                        .cpu()
                        .clamp(-1.0, 1.0)
                        .mul(32767)
                        .to(dtype=self._torch.int16)
                        .numpy()
                    )
                    pcm_chunk = speech.astype("<i2", copy=False).tobytes()
                    if not pcm_chunk:
                        continue

                    if first_chunk_at is None:
                        first_chunk_at = perf_counter()
                        logger.info(
                            "CosyVoice first audio chunk ready in %.2fs",
                            first_chunk_at - started_at,
                        )
                    chunk_count += 1
                    yield pcm_chunk

                if chunk_count == 0:
                    raise RuntimeError("CosyVoice returned no audio.")
                logger.info(
                    "CosyVoice streamed %d audio chunks in %.2fs",
                    chunk_count,
                    perf_counter() - started_at,
                )
            except Exception:
                logger.exception("CosyVoice streaming synthesis failed.")
                raise

    def _initialize_model(self):
        experiment_root = Path(
            os.environ.get("COSYVOICE_EXPERIMENT_DIR", DEFAULT_EXPERIMENT_ROOT)
        ).resolve()
        source_root = experiment_root / "CosyVoice"
        model_dir = experiment_root / "models" / MODEL_NAME
        for required_path in (
            source_root / "cosyvoice" / "cli" / "cosyvoice.py",
            source_root / "third_party" / "Matcha-TTS" / "matcha",
            source_root / "asset" / "zero_shot_prompt.wav",
            model_dir / "cosyvoice3.yaml",
        ):
            if not required_path.exists():
                raise FileNotFoundError(
                    f"CosyVoice installation file not found: {required_path}"
                )

        sys.path.insert(0, str(source_root / "third_party" / "Matcha-TTS"))
        sys.path.insert(0, str(source_root))

        import soundfile
        import torch
        import torchaudio

        def load_prompt_audio(path, *args, **kwargs):
            audio, sample_rate = soundfile.read(
                path,
                dtype="float32",
                always_2d=True,
            )
            return torch.from_numpy(audio.T.copy()), sample_rate

        torchaudio.load = load_prompt_audio

        from cosyvoice.cli.cosyvoice import AutoModel

        with _local_wetext_cache():
            model = AutoModel(
                model_dir=str(model_dir),
                fp16=torch.cuda.is_available(),
                load_trt=_tensorrt_enabled(),
            )
        return model, soundfile, torch

    @staticmethod
    def _prompt_wav_path():
        experiment_root = Path(
            os.environ.get("COSYVOICE_EXPERIMENT_DIR", DEFAULT_EXPERIMENT_ROOT)
        ).resolve()
        return experiment_root / "CosyVoice" / "asset" / "zero_shot_prompt.wav"


speech_synthesizer = CosyVoiceSynthesizer()


@app.get("/health")
def health():
    return speech_synthesizer.status()


@app.post("/api/synthesize")
def synthesize(request: SynthesisRequest):
    audio = speech_synthesizer.synthesize(request.text)
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/synthesize/stream")
def synthesize_stream(request: SynthesisRequest):
    chunks, sample_rate = speech_synthesizer.stream(request.text)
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
        logger.exception("Failed to load and warm up the CosyVoice3 model.")


def preload_model():
    Thread(
        target=_preload_model,
        name="cosyvoice-model-loader",
        daemon=True,
    ).start()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7863)
