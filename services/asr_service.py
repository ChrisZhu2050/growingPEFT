import io
import wave
from threading import Lock

import numpy as np
import torch
from fastapi import Body, FastAPI, HTTPException


MODEL_ID = "Qwen/Qwen3-ASR-0.6B-hf"
app = FastAPI(title="GrowingPEFT Qwen3-ASR")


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
        self._processor = None
        self._model = None

    def transcribe(self, audio_bytes):
        samples = _decode_wav_audio(audio_bytes)
        with self._lock:
            if self._processor is None or self._model is None:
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
                self._processor = processor
                self._model = model

            inputs = self._processor.apply_transcription_request(audio=samples).to(
                self._model.device,
                self._model.dtype,
            )
            with torch.inference_mode():
                output_ids = self._model.generate(**inputs, max_new_tokens=256)
            generated_ids = output_ids[:, inputs["input_ids"].shape[1]:]
            return self._processor.decode(
                generated_ids,
                return_format="transcription_only",
            )[0].strip()


speech_recognizer = QwenASRRecognizer()


@app.get("/health")
def health():
    return {"ready": True, "model_loaded": speech_recognizer._model is not None}


@app.post("/api/transcribe")
def transcribe(audio: bytes = Body(..., media_type="audio/wav")):
    return {"text": speech_recognizer.transcribe(audio)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7862)
