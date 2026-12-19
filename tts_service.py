import io
import wave
from threading import Lock
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel


MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
app = FastAPI(title="GrowingPEFT Qwen3-TTS")


class SynthesisRequest(BaseModel):
    text: str
    language: Literal["Auto", "Chinese", "English"] = "Auto"
    speaker: Literal[
        "Vivian", "Serena", "Uncle_Fu", "Dylan", "Eric", "Ryan", "Aiden"
    ] = "Serena"


class LocalSpeechSynthesizer:
    def __init__(self):
        self._lock = Lock()
        self._model = None

    def synthesize(self, text, language, speaker):
        with self._lock:
            if self._model is None:
                try:
                    from qwen_tts import Qwen3TTSModel
                except ImportError as error:
                    raise HTTPException(
                        status_code=503,
                        detail=f"Qwen3-TTS runtime dependencies are unavailable: {error}",
                    ) from error

                use_cuda = torch.cuda.is_available()
                self._model = Qwen3TTSModel.from_pretrained(
                    MODEL_ID,
                    device_map="cuda:0" if use_cuda else "cpu",
                    dtype=torch.bfloat16 if use_cuda else torch.float32,
                )

            samples, sample_rate = self._model.generate_custom_voice(
                text=text,
                language=language,
                speaker=speaker,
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


speech_synthesizer = LocalSpeechSynthesizer()


@app.get("/health")
def health():
    return {"ready": True, "model_loaded": speech_synthesizer._model is not None}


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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7861)
