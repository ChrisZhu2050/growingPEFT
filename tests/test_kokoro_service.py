import asyncio
import base64
import io
import json
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import wave

import torch

from services import kokoro_service
from services.kokoro_service import KokoroSpeechSynthesizer, SynthesisRequest


class FakeKModel:
    def __init__(self, repo_id):
        self.repo_id = repo_id

    def to(self, device):
        return self

    def eval(self):
        return self


class FakeKPipeline:
    calls = []

    def __init__(self, lang_code, repo_id, model, **kwargs):
        self.lang_code = lang_code

    def load_voice(self, voice):
        return None

    def __call__(self, text, voice, split_pattern):
        self.calls.append((self.lang_code, voice, text, split_pattern))
        yield SimpleNamespace(audio=torch.tensor([0.0, 0.25, -0.25]))


class KokoroSpeechSynthesizerTests(unittest.TestCase):
    def test_auto_selects_language_voice_and_returns_streamable_wav_chunks(self):
        FakeKPipeline.calls = []
        kokoro = ModuleType("kokoro")
        kokoro.KModel = FakeKModel
        kokoro.KPipeline = FakeKPipeline
        synthesizer = KokoroSpeechSynthesizer()

        with patch.dict(sys.modules, {"kokoro": kokoro}):
            english_chunks = list(
                synthesizer.synthesize_chunks("Hello there.", "Auto", "male")
            )
            chinese_chunks = list(
                synthesizer.synthesize_chunks("你好。", "Auto", "female")
            )

        self.assertEqual(len(english_chunks), 1)
        self.assertEqual(len(chinese_chunks), 1)
        self.assertEqual(
            [(call[0], call[1]) for call in FakeKPipeline.calls],
            [("a", "am_fenrir"), ("z", "zf_001")],
        )
        with wave.open(io.BytesIO(chinese_chunks[0]), "rb") as audio:
            self.assertEqual(audio.getframerate(), 24000)
            self.assertEqual(audio.getnframes(), 3)

    def test_synthesis_endpoint_streams_audio_and_completion_marker(self):
        class FakeSynthesizer:
            def synthesize_chunks(self, text, language, voice):
                self.assertions = (text, language, voice)
                yield b"wav-data"

        fake_synthesizer = FakeSynthesizer()
        with patch.object(kokoro_service, "speech_synthesizer", fake_synthesizer):
            response = kokoro_service.synthesize(
                SynthesisRequest(text="你好。", voice="female")
            )

            async def read_stream():
                return [chunk async for chunk in response.body_iterator]

            chunks = asyncio.run(read_stream())
            lines = "".join(
                chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                for chunk in chunks
            ).splitlines()
        audio_message, done_message = (json.loads(line) for line in lines)
        self.assertEqual(base64.b64decode(audio_message["audio"]), b"wav-data")
        self.assertTrue(done_message["done"])
        self.assertEqual(fake_synthesizer.assertions, ("你好。", "Auto", "female"))


if __name__ == "__main__":
    unittest.main()
