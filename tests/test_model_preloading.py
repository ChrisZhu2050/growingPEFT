import asyncio
import io
import os
import threading
import unittest
from unittest.mock import MagicMock, patch

import torch
from fastapi import HTTPException
from PIL import Image
from transformers import BatchEncoding
from services import asr_service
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

    @patch("web_app.Thread")
    def test_web_app_startup_starts_default_chat_model_loader(self, thread_class):
        with patch.object(web_app, "init_train_data_db"):
            self.run_lifespan(web_app.app)

        thread_class.assert_called_once_with(
            target=web_app._preload_default_model,
            name="chat-model-loader",
            daemon=True,
        )

    @patch.object(web_app.runtime, "start")
    def test_preload_selects_vision_model(self, start):
        web_app._preload_default_model()
        start.assert_called_once_with("qwen-vl")


class SharedVisionModelTests(unittest.TestCase):
    def setUp(self):
        self.runtime = web_app.ModelRuntime()
        self.processor = MagicMock()
        self.processor.tokenizer.eos_token_id = 2
        self.model = MagicMock()
        self.model.device = torch.device("cpu")

    def load_mock_vision_model(self):
        with patch.object(web_app.AutoProcessor, "from_pretrained", return_value=self.processor), \
                patch.object(web_app.Qwen3VLForConditionalGeneration, "from_pretrained", return_value=self.model), \
                patch.object(torch.cuda, "is_available", return_value=False):
            self.runtime.start("qwen-vl")

    def test_chat_and_ocr_use_same_loaded_model(self):
        self.load_mock_vision_model()
        self.assertIs(self.runtime._model, self.model)
        tokenizer = self.processor.tokenizer
        tokenizer.apply_chat_template.return_value = "prompt"
        tokenizer.return_value = BatchEncoding({
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        })
        tokenizer.decode.return_value = "Chat reply"
        self.model.generate.return_value = torch.tensor([[1, 2, 10, 11]])
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(self.runtime.generate([web_app.ChatMessage(role="user", content="Hello")]), "Chat reply")

        self.processor.apply_chat_template.return_value = BatchEncoding({
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]]),
        })
        self.model.generate.return_value = torch.tensor([[1, 2, 10, 11]])
        self.processor.batch_decode.return_value = ["1. First question\n2. Second question"]
        image = io.BytesIO()
        Image.new("RGB", (50, 50), "white").save(image, format="PNG")

        result = self.runtime.recognize_question(image.getvalue())

        self.assertEqual(result["text"], "1. First question\n2. Second question")
        self.assertFalse(result["truncated"])
        message = self.processor.apply_chat_template.call_args.args[0][0]
        self.assertIsInstance(message["content"][0]["image"], Image.Image)
        self.assertEqual(self.model.generate.call_count, 2)

    def test_ocr_requires_vision_model_and_rejects_invalid_image(self):
        with self.assertRaises(HTTPException) as error:
            self.runtime.recognize_question(b"image")
        self.assertEqual(error.exception.status_code, 409)
        self.load_mock_vision_model()
        with self.assertRaises(HTTPException) as error:
            self.runtime.recognize_question(b"not an image")
        self.assertEqual(error.exception.status_code, 400)

    def test_question_analysis_uses_loaded_vision_model(self):
        with self.assertRaises(HTTPException) as error:
            self.runtime.analyze_question("prompt")
        self.assertEqual(error.exception.status_code, 409)
        self.load_mock_vision_model()
        tokenizer = self.processor.tokenizer
        tokenizer.apply_chat_template.return_value = "rendered"
        tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[1, 2]])})
        self.model.generate.return_value = torch.tensor([[1, 2, 10, 11]])
        tokenizer.decode.return_value = '{"question_type_id":1,"knowledge_point_ids":[]}'
        self.assertEqual(
            self.runtime.analyze_question("classify this"),
            '{"question_type_id":1,"knowledge_point_ids":[]}',
        )
        messages = tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0]["content"], "classify this")
        self.model.generate.assert_called_once()

    def test_ocr_flags_output_that_reaches_token_limit(self):
        self.load_mock_vision_model()
        self.processor.apply_chat_template.return_value = BatchEncoding({
            "input_ids": torch.tensor([[1, 2]]),
        })
        self.model.generate.return_value = torch.tensor([[1, 2, 10, 11]])
        self.processor.batch_decode.return_value = ["Partial text"]
        image = io.BytesIO()
        Image.new("RGB", (10, 10)).save(image, format="PNG")
        with patch.object(web_app, "OCR_MAX_NEW_TOKENS", 2):
            self.assertTrue(self.runtime.recognize_question(image.getvalue())["truncated"])

    def test_vision_model_reserves_gpu_memory(self):
        gib = 1024 ** 3
        with patch.object(web_app.AutoProcessor, "from_pretrained", return_value=self.processor), \
                patch.object(web_app.Qwen3VLForConditionalGeneration, "from_pretrained", return_value=self.model) as load, \
                patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(web_app, "_available_gpu_memory", return_value=9 * gib), \
                patch.object(torch.cuda, "current_device", return_value=0), \
                patch.object(torch.cuda, "empty_cache"):
            self.runtime.start("qwen-vl")
        self.assertEqual(load.call_args.kwargs["max_memory"][0], 6 * gib)

    @unittest.skipUnless(os.name == "nt", "Windows driver memory accounting")
    def test_driver_memory_limits_cuda_free_memory(self):
        properties = MagicMock()
        properties.uuid = "test-uuid"
        result = MagicMock()
        result.stdout = "5000\n"
        with patch.object(torch.cuda, "mem_get_info", return_value=(14 * 1024 ** 3, 16 * 1024 ** 3)), \
                patch.object(torch.cuda, "get_device_properties", return_value=properties), \
                patch.object(web_app.subprocess, "run", return_value=result) as smi:
            self.assertEqual(web_app._available_gpu_memory(0), 5000 * 1024 ** 2)
        self.assertIn("--id=GPU-test-uuid", smi.call_args.args[0])

    @unittest.skipUnless(os.name == "nt", "Windows driver memory accounting")
    def test_missing_gpu_telemetry_uses_cpu(self):
        properties = MagicMock()
        properties.uuid = "test-uuid"
        with patch.object(torch.cuda, "mem_get_info", return_value=(14 * 1024 ** 3, 16 * 1024 ** 3)), \
                patch.object(torch.cuda, "get_device_properties", return_value=properties), \
                patch.object(web_app.subprocess, "run", side_effect=FileNotFoundError), \
                self.assertLogs("web_app", level="WARNING"):
            self.assertEqual(web_app._available_gpu_memory(0), 0)

    def test_ocr_reports_busy_shared_model(self):
        held = threading.Event()
        release = threading.Event()

        def hold_lock():
            with self.runtime._lock:
                held.set()
                release.wait(5)

        thread = threading.Thread(target=hold_lock)
        thread.start()
        try:
            self.assertTrue(held.wait(5))
            with self.assertRaises(HTTPException) as error:
                self.runtime.recognize_question(b"image")
            self.assertEqual(error.exception.status_code, 429)
        finally:
            release.set()
            thread.join()


if __name__ == "__main__":
    unittest.main()
