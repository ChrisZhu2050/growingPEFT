import unittest
from unittest.mock import call, patch

from huggingface_hub.errors import LocalEntryNotFoundError
from fastapi import HTTPException

from services.tts_service import MODEL_ID, LocalSpeechSynthesizer, _resolve_model_path


class TtsModelCacheTests(unittest.TestCase):
    @patch("huggingface_hub.snapshot_download", return_value="C:/models/qwen-tts")
    def test_uses_cached_snapshot_without_contacting_hub(self, snapshot_download):
        path = _resolve_model_path()

        self.assertEqual(path, "C:/models/qwen-tts")
        snapshot_download.assert_called_once_with(MODEL_ID, local_files_only=True)

    @patch(
        "huggingface_hub.snapshot_download",
        side_effect=[LocalEntryNotFoundError("Not cached"), "C:/models/qwen-tts"],
    )
    def test_downloads_snapshot_when_not_cached(self, snapshot_download):
        path = _resolve_model_path()

        self.assertEqual(path, "C:/models/qwen-tts")
        self.assertEqual(
            snapshot_download.call_args_list,
            [call(MODEL_ID, local_files_only=True), call(MODEL_ID)],
        )

    def test_failed_load_is_not_retried_on_every_request(self):
        synthesizer = LocalSpeechSynthesizer()
        synthesizer._load_error = "429 Client Error: Too Many Requests"

        with self.assertRaises(HTTPException) as error:
            synthesizer.load()

        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("Restart the TTS service", error.exception.detail)


if __name__ == "__main__":
    unittest.main()
