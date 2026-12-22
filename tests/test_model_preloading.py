import asyncio
import unittest
from unittest.mock import patch

from services import asr_service, cosyvoice_service
import web_app


class ModelPreloadingTests(unittest.TestCase):
    def run_lifespan(self, app):
        async def enter_lifespan():
            async with app.router.lifespan_context(app):
                pass

        asyncio.run(enter_lifespan())

    @patch("services.asr_service.Thread")
    def test_asr_startup_starts_model_loader(self, thread_class):
        self.run_lifespan(asr_service.app)

        thread_class.assert_called_once_with(
            target=asr_service._preload_model,
            name="asr-model-loader",
            daemon=True,
        )

    @patch("services.cosyvoice_service.Thread")
    def test_cosyvoice_startup_starts_model_loader(self, thread_class):
        self.run_lifespan(cosyvoice_service.app)

        thread_class.assert_called_once_with(
            target=cosyvoice_service._preload_model,
            name="cosyvoice-model-loader",
            daemon=True,
        )

    @patch("web_app.Thread")
    def test_web_app_startup_starts_default_chat_model_loader(self, thread_class):
        self.run_lifespan(web_app.app)

        thread_class.assert_called_once_with(
            target=web_app._preload_default_model,
            name="chat-model-loader",
            daemon=True,
        )


if __name__ == "__main__":
    unittest.main()
