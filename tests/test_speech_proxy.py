import asyncio
import json
import unittest
from email.message import Message
from unittest.mock import patch

import web_app


class FakeUpstreamResponse:
    def __init__(self, content):
        self.content = content
        self.headers = Message()
        self.headers["Content-Type"] = "audio/wav"
        self.closed = False

    def read1(self, size):
        chunk, self.content = self.content[:size], self.content[size:]
        return chunk

    def close(self):
        self.closed = True


class SpeechProxyTests(unittest.TestCase):
    def test_synthesis_routes_all_languages_to_qwen_and_preserves_wav(self):
        for text, speaker in (("Hello.", "Ryan"), ("你好。", "Serena")):
            with self.subTest(text=text):
                upstream_body = b"RIFF....WAVE"
                upstream = FakeUpstreamResponse(upstream_body)

                with patch("web_app.urlopen", return_value=upstream) as urlopen:
                    response = web_app.synthesize(
                        web_app.SynthesisRequest(text=text, speaker=speaker)
                    )

                    async def read_stream():
                        return [chunk async for chunk in response.body_iterator]

                    chunks = asyncio.run(read_stream())

                upstream_request = urlopen.call_args.args[0]
                payload = json.loads(upstream_request.data)
                self.assertEqual(
                    upstream_request.full_url,
                    "http://127.0.0.1:7861/api/synthesize",
                )
                self.assertEqual(payload["language"], "Auto")
                self.assertEqual(payload["speaker"], speaker)
                self.assertEqual(response.media_type, "audio/wav")
                self.assertEqual(b"".join(chunks), upstream_body)
                self.assertTrue(upstream.closed)


if __name__ == "__main__":
    unittest.main()
