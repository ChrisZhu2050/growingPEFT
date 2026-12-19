import io
import wave
import unittest

from fastapi import HTTPException

from services.asr_service import _decode_wav_audio


def make_wav(sample_rate=16000, channels=1, sample_width=2, frames=b"\x00\x00"):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio_file:
        audio_file.setnchannels(channels)
        audio_file.setsampwidth(sample_width)
        audio_file.setframerate(sample_rate)
        audio_file.writeframes(frames)
    return buffer.getvalue()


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


if __name__ == "__main__":
    unittest.main()
