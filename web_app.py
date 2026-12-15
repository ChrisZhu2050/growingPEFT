import gc
import os
import shutil
import tempfile
import wave
from pathlib import Path
from threading import Lock, RLock
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from base_options import MODELS, SYSTEM_PROMPT, render


WEB_DIR = Path(__file__).parent / "web"
app = FastAPI(title="GrowingPEFT Tutor")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]


class StartRequest(BaseModel):
    model_key: str


class ModelRuntime:
    def __init__(self):
        self._lock = RLock()
        self._model = None
        self._tokenizer = None
        self._model_key = None

    def status(self):
        with self._lock:
            return {"loaded": self._model is not None, "model_key": self._model_key}

    def start(self, model_key):
        if model_key not in MODELS:
            raise HTTPException(status_code=400, detail="Unknown model name.")

        with self._lock:
            if self._model is not None and self._model_key == model_key:
                return self.status()

            self._unload()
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
            self._tokenizer = tokenizer
            self._model = model
            self._model_key = model_key
            return self.status()

    def stop(self):
        with self._lock:
            self._unload()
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
                "content": SYSTEM_PROMPT + "\nRespond in Chinese unless the student asks otherwise.",
            }]
            messages.extend(
                {"role": message.role, "content": message.content}
                for message in history
            )
            prompt = render(self._tokenizer, messages, enable_thinking=False)
            encoded = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            with torch.inference_mode():
                output = self._model.generate(
                    **encoded,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            return self._tokenizer.decode(
                output[0][encoded.input_ids.shape[1]:],
                skip_special_tokens=True,
            ).strip()


class OfflineSpeechRecognizer:
    def __init__(self):
        self._lock = Lock()
        self._model = None

    def transcribe(self, audio_path):
        with self._lock:
            if self._model is None:
                from transformers import pipeline

                self._model = pipeline(
                    "automatic-speech-recognition",
                    model="openai/whisper-base",
                    device=-1,
                    chunk_length_s=30,
                    stride_length_s=(5, 5),
                )
            with wave.open(audio_path, "rb") as audio_file:
                if (
                    audio_file.getnchannels() != 1
                    or audio_file.getsampwidth() != 2
                    or audio_file.getframerate() != 16000
                ):
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid audio format. Refresh the page and try again.",
                    )
                samples = np.frombuffer(
                    audio_file.readframes(audio_file.getnframes()),
                    dtype="<i2",
                ).astype(np.float32) / 32768.0
            result = self._model({"raw": samples, "sampling_rate": 16000})
            return result["text"].strip()


runtime = ModelRuntime()
speech_recognizer = OfflineSpeechRecognizer()


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status")
def status():
    return runtime.status()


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
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_path = temp_file.name
            shutil.copyfileobj(audio.file, temp_file)
        if os.path.getsize(temp_path) == 0:
            raise HTTPException(status_code=400, detail="No audio was recorded.")
        return {"text": speech_recognizer.transcribe(temp_path)}
    finally:
        audio.file.close()
        if temp_path is not None and os.path.exists(temp_path):
            os.unlink(temp_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=7860)
