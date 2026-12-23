import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from services.cosyvoice_service import (
    CosyVoiceSynthesizer,
    _local_wetext_cache,
    _tensorrt_enabled,
)
import web_app


class LocalSpeechSynthesizerTests(unittest.TestCase):
    @patch("web_app.urlopen")
    def test_sends_text_to_local_service_and_returns_wav(self, urlopen):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"wav-data"
        urlopen.return_value = response

        result = web_app.LocalSpeechSynthesizer().synthesize("Hello")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:7863/api/synthesize")
        self.assertEqual(json.loads(request.data), {"text": "Hello"})
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 180)
        self.assertEqual(result, b"wav-data")

    @patch.object(web_app.speech_synthesizer, "synthesize", return_value=b"wav-data")
    def test_synthesis_endpoint_returns_wav(self, synthesize):
        response = web_app.synthesize_speech(
            web_app.SpeechSynthesisRequest(text="Hello")
        )

        self.assertEqual(response.media_type, "audio/wav")
        self.assertEqual(response.body, b"wav-data")
        synthesize.assert_called_once_with("Hello")

    @patch.object(web_app.speech_synthesizer, "synthesize")
    def test_synthesis_endpoint_rejects_blank_text(self, synthesize):
        with self.assertRaises(HTTPException) as error:
            web_app.synthesize_speech(web_app.SpeechSynthesisRequest(text="  "))

        self.assertEqual(error.exception.status_code, 400)
        synthesize.assert_not_called()

    @patch("web_app.urlopen")
    def test_forwards_service_error_details(self, urlopen):
        urlopen.side_effect = web_app.HTTPError(
            "http://127.0.0.1:7863/api/synthesize",
            503,
            "Service Unavailable",
            None,
            io.BytesIO(b'{"detail":"still warming up"}'),
        )

        with self.assertRaises(HTTPException) as error:
            web_app.LocalSpeechSynthesizer().synthesize("Hello")

        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(error.exception.detail, "still warming up")


class CosyVoiceRuntimeTests(unittest.TestCase):
    def test_wetext_uses_local_model_cache_and_restores_downloader(self):
        wetext_module = MagicMock()
        original_download = MagicMock(return_value="cached-model")
        wetext_module.snapshot_download = original_download

        with _local_wetext_cache(wetext_module):
            self.assertEqual(
                wetext_module.snapshot_download("pengzhendong/wetext"),
                "cached-model",
            )

        original_download.assert_called_once_with(
            "pengzhendong/wetext",
            local_files_only=True,
        )
        self.assertIs(wetext_module.snapshot_download, original_download)

    def test_tensorrt_is_opt_in(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(_tensorrt_enabled())

        with patch.dict(os.environ, {"COSYVOICE_LOAD_TRT": "1"}, clear=True):
            self.assertTrue(_tensorrt_enabled())

    def test_runtime_reports_not_ready_before_model_load(self):
        runtime = CosyVoiceSynthesizer()

        self.assertEqual(
            runtime.status(),
            {
                "ready": False,
                "model_loaded": False,
                "loading": False,
                "warming_up": False,
                "error": None,
            },
        )

    def test_runtime_rejects_empty_speech_text(self):
        with self.assertRaises(HTTPException) as error:
            CosyVoiceSynthesizer().synthesize("  ")

        self.assertEqual(error.exception.status_code, 400)

    def test_runtime_reports_loading_model_as_unavailable(self):
        runtime = CosyVoiceSynthesizer()
        runtime._loading = True

        with self.assertRaises(HTTPException) as error:
            runtime.synthesize("Hello")

        self.assertEqual(error.exception.status_code, 503)
        self.assertIn("still loading", error.exception.detail)


if __name__ == "__main__":
    unittest.main()
