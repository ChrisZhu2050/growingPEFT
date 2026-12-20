import unittest
from unittest.mock import patch

from services import asr_service, tts_service
import web_app


class ModelPreloadingTests(unittest.TestCase):
    @patch("services.asr_service.Thread")
    def test_asr_startup_starts_model_loader(self, thread_class):
        asr_service.preload_model()

        thread_class.assert_called_once_with(
            target=asr_service._preload_model,
            name="asr-model-loader",
            daemon=True,
        )

    @patch("services.tts_service.Thread")
    def test_tts_startup_starts_model_loader(self, thread_class):
        tts_service.preload_model()

        thread_class.assert_called_once_with(
            target=tts_service._preload_model,
            name="tts-model-loader",
            daemon=True,
        )

    @patch("web_app.Thread")
    def test_web_app_startup_starts_default_chat_model_loader(self, thread_class):
        web_app.preload_default_model()

        thread_class.assert_called_once_with(
            target=web_app._preload_default_model,
            name="chat-model-loader",
            daemon=True,
        )


if __name__ == "__main__":
    unittest.main()
