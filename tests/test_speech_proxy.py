import io
import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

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

    @patch("web_app.urlopen")
    def test_sends_trace_id_to_local_synthesis_service(self, urlopen):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"wav-data"
        urlopen.return_value = response

        web_app.LocalSpeechSynthesizer().synthesize("Hello", "trace-123")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("X-trace-id"), "trace-123")

    @patch("web_app.urlopen")
    def test_sends_selected_voice_to_local_synthesis_service(self, urlopen):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b"wav-data"
        urlopen.return_value = response

        web_app.LocalSpeechSynthesizer().synthesize("Hello", voice_id="sample")

        request = urlopen.call_args.args[0]
        self.assertEqual(
            json.loads(request.data),
            {"text": "Hello", "voice_id": "sample"},
        )

    @patch.object(web_app.speech_synthesizer, "synthesize", return_value=b"wav-data")
    def test_synthesis_endpoint_returns_wav(self, synthesize):
        response = web_app.synthesize_speech(
            web_app.SpeechSynthesisRequest(text="Hello")
        )

        self.assertEqual(response.media_type, "audio/wav")
        self.assertEqual(response.body, b"wav-data")
        synthesize.assert_called_once_with("Hello", "-", None)

    @patch.object(web_app.speech_synthesizer, "synthesize", return_value=b"wav-data")
    def test_synthesis_endpoint_forwards_trace_id(self, synthesize):
        web_app.synthesize_speech(
            web_app.SpeechSynthesisRequest(text="Hello"),
            trace_id="trace-123",
        )

        synthesize.assert_called_once_with("Hello", "trace-123", None)

    @patch.object(web_app.speech_synthesizer, "synthesize", return_value=b"wav-data")
    def test_synthesis_endpoint_forwards_selected_voice(self, synthesize):
        web_app.synthesize_speech(
            web_app.SpeechSynthesisRequest(text="Hello", voice_id="sample"),
            trace_id="trace-123",
        )

        synthesize.assert_called_once_with("Hello", "trace-123", "sample")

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
    def test_asr_proxy_forwards_trace_id(self, urlopen):
        response = MagicMock()
        response.__enter__.return_value = response
        response.read.return_value = b'{"text":"recognized"}'
        urlopen.return_value = response

        result = web_app.LocalSpeechRecognizer().transcribe(b"wav-data", "trace-123")

        self.assertEqual(result, "recognized")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.get_header("X-trace-id"), "trace-123")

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
        stream.assert_called_once_with("Hello", None)

    @patch.object(web_app.speech_synthesizer, "stream", return_value=(iter([b"pcm"]), 24000))
    def test_streaming_synthesis_endpoint_forwards_selected_voice(self, stream):
        web_app.synthesize_speech_stream(
            web_app.SpeechSynthesisRequest(text="Hello", voice_id="sample")
        )

        stream.assert_called_once_with("Hello", "sample")


if __name__ == "__main__":
    unittest.main()
