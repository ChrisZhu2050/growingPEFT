import io
import sys
import types
import wave
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from services.asr_service import QwenASRRecognizer, _decode_wav_audio


def make_wav(sample_rate=16000, channels=1, sample_width=2, frames=b"\x00\x00"):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setnchannels(channels)
        audio_file.setsampwidth(sample_width)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(frames)
    return buffer.getvalue()


class ModelInputs(dict):
    def to(self, device, dtype):
        return self


class DecodeWavAudioTests(unittest.TestCase):
    def test_decodes_mono_16khz_pcm(self):
        samples = _decode_wav_audio(make_wav(frames=b"\x00\x40\x00\xc0"))

        self.assertEqual(samples.tolist(), [0.5, -0.5])

    def test_rejects_empty_audio(self):
        with self.assertRaises(HTTPException) as error:
            _decode_wav_audio(b"")

        self.assertEqual(error.exception.status_code, 400)
        self.assertEqual(error.exception.detail, "No audio was recorded.")

    def test_rejects_unsupported_audio_format(self):
        with self.assertRaises(HTTPException) as error:
            _decode_wav_audio(make_wav(sample_rate=44100))

        self.assertEqual(error.exception.status_code, 400)
        self.assertIn("Invalid audio format", error.exception.detail)

    def test_rejects_malformed_wav(self):
        with self.assertRaises(HTTPException) as error:
            _decode_wav_audio(b"not a wav file")

        self.assertEqual(error.exception.status_code, 400)


class ASRWarmupTests(unittest.TestCase):
    def _transformers_module(self, processor, model):
        transformers = types.ModuleType("transformers")
        transformers.AutoProcessor = MagicMock()
        transformers.AutoProcessor.from_pretrained.return_value = processor
        transformers.AutoModelForMultimodalLM = MagicMock()
        transformers.AutoModelForMultimodalLM.from_pretrained.return_value = model
        return transformers

    def test_load_warms_model_once_before_reporting_ready(self):
        recognizer = QwenASRRecognizer()
        processor = MagicMock()
        model = MagicMock()
        model.device = "cpu"
        model.dtype = "float32"
        model_inputs = ModelInputs(input_ids=object())
        processor.apply_transcription_request.return_value = model_inputs
        transformers = self._transformers_module(processor, model)

        def generate(**_kwargs):
            status = recognizer.status()
            self.assertTrue(status["loading"])
            self.assertTrue(status["warming_up"])
            self.assertFalse(status["ready"])

        model.generate.side_effect = generate
        with (
            patch.dict(sys.modules, {"transformers": transformers}),
            patch("services.asr_service.torch.cuda.is_available", return_value=False),
        ):
            status = recognizer.load()
            recognizer.load()

        self.assertTrue(status["ready"])
        self.assertTrue(status["model_loaded"])
        self.assertFalse(status["loading"])
        self.assertFalse(status["warming_up"])
        processor.apply_transcription_request.assert_called_once()
        self.assertEqual(
            processor.apply_transcription_request.call_args.kwargs["audio"].shape,
            (16000,),
        )
        model.generate.assert_called_once_with(
            input_ids=model_inputs["input_ids"],
            max_new_tokens=16,
        )

    def test_warmup_failure_is_visible_and_not_ready(self):
        recognizer = QwenASRRecognizer()
        processor = MagicMock()
        model = MagicMock()
        model.device = "cpu"
        model.dtype = "float32"
        model.generate.side_effect = RuntimeError("warmup failed")
        processor.apply_transcription_request.return_value = ModelInputs(
            input_ids=object()
        )
        transformers = self._transformers_module(processor, model)

        with (
            patch.dict(sys.modules, {"transformers": transformers}),
            patch("services.asr_service.torch.cuda.is_available", return_value=False),
            self.assertRaisesRegex(RuntimeError, "warmup failed"),
        ):
            recognizer.load()

        status = recognizer.status()
        self.assertFalse(status["ready"])
        self.assertFalse(status["model_loaded"])
        self.assertFalse(status["loading"])
        self.assertFalse(status["warming_up"])
        self.assertEqual(status["error"], "warmup failed")


if __name__ == "__main__":
    unittest.main()
