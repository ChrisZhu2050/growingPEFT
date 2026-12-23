import io
import json
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

from services.cosyvoice_service import (
    CosyVoiceSynthesizer,
    PROMPT_TEXT,
    WARMUP_TEXT,
    _ZERO_SHOT_SPK_ID,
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

    @patch("web_app.urlopen")
    def test_forwards_audio_chunks_from_streaming_service(self, urlopen):
        response = MagicMock()
        response.headers.get.return_value = "24000"
        response.read1.side_effect = [b"first", b"second", b""]
        urlopen.return_value = response

        chunks, sample_rate = web_app.LocalSpeechSynthesizer().stream("Hello")

        self.assertEqual(sample_rate, "24000")
        self.assertEqual(list(chunks), [b"first", b"second"])
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.full_url,
            "http://127.0.0.1:7863/api/synthesize/stream",
        )
        self.assertEqual(json.loads(request.data), {"text": "Hello"})

    @patch.object(web_app.speech_synthesizer, "stream", return_value=(iter([b"pcm"]), 24000))
    def test_streaming_synthesis_endpoint_returns_pcm_stream(self, stream):
        response = web_app.synthesize_speech_stream(
            web_app.SpeechSynthesisRequest(text="Hello")
        )

        self.assertEqual(response.media_type, "application/octet-stream")
        self.assertEqual(response.headers["x-audio-sample-rate"], "24000")
        self.assertEqual(response.headers["x-audio-format"], "pcm_s16le")
        stream.assert_called_once_with("Hello")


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

    def test_runtime_caches_reference_audio_for_warmup_and_synthesis(self):
        runtime = CosyVoiceSynthesizer()
        model = MagicMock()
        model.sample_rate = 24000
        model.inference_zero_shot.side_effect = [
            iter([]),
            iter([{"tts_speech": object()}]),
        ]
        soundfile = MagicMock()
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.cat.return_value.squeeze.return_value.numpy.return_value = [0.0]
        prompt_path = "prompt.wav"

        with (
            patch.object(runtime, "_initialize_model", return_value=(model, soundfile, torch)),
            patch.object(runtime, "_prompt_wav_path", return_value=prompt_path),
        ):
            runtime.load()
            runtime.synthesize("Hello")

        model.add_zero_shot_spk.assert_called_once_with(
            PROMPT_TEXT,
            prompt_path,
            _ZERO_SHOT_SPK_ID,
        )
        self.assertEqual(model.inference_zero_shot.call_count, 2)
        expected_texts = (WARMUP_TEXT, "Hello")
        for call, text in zip(model.inference_zero_shot.call_args_list, expected_texts):
            self.assertEqual(call.args, (text, PROMPT_TEXT, prompt_path))
            self.assertEqual(call.kwargs["zero_shot_spk_id"], _ZERO_SHOT_SPK_ID)

    def test_runtime_streams_pcm16_chunks_from_cosyvoice(self):
        runtime = CosyVoiceSynthesizer()
        model = MagicMock()
        model.sample_rate = 24000
        model.inference_zero_shot.return_value = iter([
            {"tts_speech": web_app.torch.tensor([[0.5, -0.5]])},
        ])
        runtime._model = model
        runtime._torch = web_app.torch

        with patch.object(runtime, "_prompt_wav_path", return_value="prompt.wav"):
            chunks, sample_rate = runtime.stream("Hello")
            pcm_chunks = list(chunks)

        self.assertEqual(sample_rate, 24000)
        self.assertEqual(pcm_chunks, [b"\xff\x3f\x01\xc0"])
        model.inference_zero_shot.assert_called_once_with(
            "Hello",
            PROMPT_TEXT,
            "prompt.wav",
            zero_shot_spk_id=_ZERO_SHOT_SPK_ID,
            stream=True,
            text_frontend=False,
        )


if __name__ == "__main__":
    unittest.main()
