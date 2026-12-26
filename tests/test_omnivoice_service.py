import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi import HTTPException

from services.omnivoice_service import OmniVoiceSynthesizer, _voice_profiles


class OmniVoiceProfileTests(unittest.TestCase):
    def test_discovers_reference_audio_with_matching_transcript(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            voice_dir = Path(temp_dir)
            (voice_dir / "sample_voice.wav").touch()
            (voice_dir / "sample_voice.txt").write_text(
                "Reference transcript",
                encoding="utf-8",
            )
            (voice_dir / "missing_transcript.wav").touch()

            with (
                patch("services.omnivoice_service.VOICE_DIR", voice_dir),
                patch(
                    "services.omnivoice_service._reference_audio_path",
                    return_value=Path(temp_dir) / "default.wav",
                ),
            ):
                profiles = _voice_profiles()

        self.assertEqual(set(profiles), {"default", "sample_voice"})
        self.assertEqual(profiles["sample_voice"]["name"], "Sample Voice")
        self.assertEqual(profiles["sample_voice"]["text"], "Reference transcript")

    def test_generates_with_selected_voice_prompt(self):
        runtime = OmniVoiceSynthesizer()
        prompt = object()
        runtime._voice_profiles = {
            "sample": {"id": "sample", "name": "Sample", "audio": Path("sample.wav"), "text": "hello"}
        }
        runtime._voice_prompts = {"sample": prompt}
        runtime._model = MagicMock()
        runtime._model.generate.return_value = [np.array([0.1, -0.1])]
        runtime._sample_rate = 24000
        runtime._num_steps = 16

        with (
            patch.object(runtime, "load") as load,
            patch("services.omnivoice_service.torch.cuda.is_available", return_value=False),
        ):
            samples, sample_rate, _inference_ms, _queue_ms = runtime._generate(
                "Hello",
                "sample",
            )

        load.assert_called_once_with()
        self.assertEqual(sample_rate, 24000)
        np.testing.assert_allclose(samples, np.array([0.1, -0.1]))
        runtime._model.generate.assert_called_once_with(
            text="Hello",
            voice_clone_prompt=prompt,
            num_step=16,
        )

    def test_rejects_unknown_voice_without_loading_model(self):
        runtime = OmniVoiceSynthesizer()

        with patch.object(runtime, "load") as load:
            with self.assertRaises(HTTPException) as error:
                runtime._generate("Hello", "missing")

        self.assertEqual(error.exception.status_code, 400)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
