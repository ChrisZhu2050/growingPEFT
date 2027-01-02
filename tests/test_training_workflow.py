import base64
import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from services import ocr_worker, training_api, training_db, training_workflow
from services.training_api import router as question_router


class PassageAudioLimitTest(unittest.TestCase):
    def test_audio_size_limit(self):
        size = 50 * 1024 * 1024
        audio = {"filename": "test.wav", "content_type": "audio/wav"}
        audio["data"] = base64.b64encode(b"a" * size).decode("ascii")
        training_api.PassageAudioInput(**audio)
        audio["data"] = base64.b64encode(b"a" * (size + 1)).decode("ascii")
        with self.assertRaises(ValidationError):
            training_api.PassageAudioInput(**audio)


class OCRRequestTest(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(question_router)
        self.runtime = Mock()
        app.state.ocr_runtime = self.runtime
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def test_only_one_ocr_request_runs_at_a_time(self):
        started = threading.Event()
        finish = threading.Event()

        def fake_ocr(_image):
            started.set()
            if not finish.wait(10):
                raise TimeoutError("Test did not release OCR.")
            return {"text": "recognized", "lines": []}

        upload = {"image": ("question.png", b"test-image", "image/png")}
        with patch.object(self.runtime, "recognize_question", side_effect=fake_ocr) as runner:
            with ThreadPoolExecutor(max_workers=1) as pool:
                first = pool.submit(self.client.post, "/api/training/ocr", files=upload)
                try:
                    self.assertTrue(started.wait(5))
                    second = self.client.post("/api/training/ocr", files=upload)
                    self.assertEqual(second.status_code, 429)
                    self.assertEqual(runner.call_count, 1)
                finally:
                    finish.set()
                self.assertEqual(first.result(timeout=10).json()["text"], "recognized")

    def test_runtime_error_releases_lock(self):
        upload = {"image": ("question.png", b"test-image", "image/png")}
        with patch.object(self.runtime, "recognize_question", side_effect=[
                HTTPException(409, "Load Qwen3-VL-4B"), {"text": "ok", "lines": []}]):
            self.assertEqual(self.client.post("/api/training/ocr", files=upload).status_code, 409)
            self.assertEqual(self.client.post("/api/training/ocr", files=upload).status_code, 200)

    def test_rejects_non_image_upload(self):
        upload = {"image": ("question.txt", b"test-image", "text/plain")}
        response = self.client.post("/api/training/ocr", files=upload)
        self.assertEqual(response.status_code, 400)
        self.runtime.recognize_question.assert_not_called()


class OCRImageTest(unittest.TestCase):
    def test_color_cleanup_is_optional_and_preserves_black_print(self):
        image = Image.new("RGB", (3, 1))
        image.putdata([(0, 0, 0), (210, 20, 20), (20, 30, 220)])
        cleaned = ocr_worker.remove_colored_marks(image)
        self.assertEqual([cleaned.getpixel((x, 0)) for x in range(3)],
                         [(0, 0, 0), (255, 255, 255), (255, 255, 255)])
        self.assertEqual(image.getpixel((1, 0)), (210, 20, 20))

    def test_overlapping_regions_merge_and_keep_new_lines(self):
        def result(texts, boxes, scores):
            return [{"rec_texts": texts, "rec_scores": scores, "rec_polys": [
                [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                for x0, y0, x1, y1 in boxes
            ]}]

        class FakeEngine:
            def predict(self, path):
                index = int(Path(path).stem.split("-")[-1])
                if index == 0:
                    return result(["First"], [(10, 70, 40, 80)], [0.8])
                if index == 1:
                    return result(["First", "Seam"], [(15, 103, 59, 117), (15, 1900, 59, 1910)], [0.9, 0.9])
                return result(["Seam", "Second"], [(15, 108, 59, 118), (15, 700, 59, 710)], [0.9, 0.9])

        with tempfile.TemporaryDirectory() as directory:
            lines = ocr_worker.recognize_image(FakeEngine(), Image.new("RGB", (100, 3000)), directory)
        self.assertEqual([line["text"] for line in lines], ["First", "Seam", "Second"])
        self.assertEqual(lines[0]["confidence"], 0.9)

    def test_original_fallback_keeps_black_text_but_filters_colored_line(self):
        image = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 20, 20), fill="black")
        draw.rectangle((40, 10, 50, 20), fill="red")

        class FakeEngine:
            def predict(self, path):
                if Path(path).stem == "region-0":
                    return [{"rec_texts": ["First", "Note"], "rec_scores": [0.9, 0.9],
                             "rec_polys": [[[10, 10], [20, 10], [20, 20], [10, 20]],
                                           [[40, 10], [50, 10], [50, 20], [40, 20]]]}]
                return [{"rec_texts": [], "rec_scores": [], "rec_polys": []}]

        with tempfile.TemporaryDirectory() as directory:
            lines = ocr_worker.recognize_image(FakeEngine(), ocr_worker.remove_colored_marks(image),
                                               directory, original=image)
        self.assertEqual([line["text"] for line in lines], ["First"])


class TrainingWorkflowTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.train_patch = patch.object(training_db, "TRAIN_DB", root / "Train_Data.db")
        self.user_patch = patch.object(training_db, "USER_DB", root / "User_Agent.db")
        self.train_patch.start()
        self.user_patch.start()
        self.password_patch = patch.dict(os.environ, {"GROWINGPEFT_DB_PASSWORD": "test-password"})
        self.password_patch.start()
        training_db.initialize()
        app = FastAPI()
        app.include_router(question_router)
        app.include_router(training_workflow.router)
        self.client = TestClient(app)
        self.client.__enter__()
        self.addCleanup(self.directory.cleanup)
        self.addCleanup(self.train_patch.stop)
        self.addCleanup(self.user_patch.stop)
        self.addCleanup(self.password_patch.stop)
        self.addCleanup(self.client.__exit__, None, None, None)

    def create_question(self, section="Language Form and Meaning", question_type="grammar",
                        passage="", passage_id=None):
        knowledge = self.client.post("/api/training/knowledge", json={"name": "simple past", "type": "knowledge"})
        self.assertEqual(knowledge.status_code, 201, knowledge.text)
        question = {
            "section": section, "question_type": question_type, "passage": passage,
            "question": "She ___ to the park yesterday.", "option_a": "go", "option_b": "went",
            "option_c": "gone", "option_d": "going", "correct_answer": "B",
            "knowledge_point_id": knowledge.json()["id"], "explanation": "Yesterday requires the simple past.",
            "verified": True,
        }
        if passage_id is not None:
            question["passage_id"] = passage_id
            question["passage"] = None
        response = self.client.post("/api/training/questions", json=question)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def listening_batch(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "listening", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "Detail", "question": "What did you hear?",
            "option_a": "A", "option_b": "B", "option_c": "C", "option_d": "D",
            "correct_answer": "A", "knowledge_point_id": knowledge["id"],
            "explanation": "The speaker said A.", "verified": True,
        }
        audio = {"filename": "listening.wav", "content_type": "audio/wav",
                 "data": base64.b64encode(b"recording\x00bytes\xff").decode("ascii")}
        return {"section": "Listening", "passage_audio": audio, "questions": [item, item.copy()]}

    def test_audio_only_batch_round_trip_shared_replacement_and_transcript(self):
        payload = self.listening_batch()
        response = self.client.post("/api/training/questions/batch", json=payload)
        self.assertEqual(response.status_code, 201, response.text)
        first, second = response.json()
        passage_id = first["passage_id"]
        self.assertEqual(second["passage_id"], passage_id)
        self.assertIsNone(first["passage"])
        passage = self.client.get("/api/training/passages").json()[0]
        self.assertTrue(passage["has_audio"])
        self.assertEqual(passage["audio_filename"], "listening.wav")
        training_db.initialize()
        audio = self.client.get(f"/api/training/passages/{passage_id}/audio")
        self.assertEqual(audio.content, b"recording\x00bytes\xff")
        self.assertEqual(audio.headers["content-type"], "audio/wav")
        with training_db.connect() as connection:
            row = connection.execute(
                "SELECT typeof(audio_data) AS kind FROM user_agent.passages WHERE id = ?", (passage_id,)
            ).fetchone()
            self.assertEqual(row["kind"], "blob")
        self.assertNotIn(b"recording\x00bytes\xff", training_db.USER_DB.read_bytes())

        updated = {**payload, "passage_id": passage_id, "passage": "A reviewed transcript.",
                   "passage_audio": {**payload["passage_audio"],
                                     "data": base64.b64encode(b"new audio").decode("ascii")},
                   "questions": [payload["questions"][0]]}
        response = self.client.post("/api/training/questions/batch", json=updated)
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(self.client.get(f"/api/training/passages/{passage_id}/audio").content, b"new audio")
        self.assertEqual(self.client.get(f"/api/training/questions/{second['id']}").json()["passage"],
                         "A reviewed transcript.")

    def test_audio_validation_and_batch_failure_are_atomic(self):
        payload = self.listening_batch()
        invalid = {**payload, "passage_audio": {**payload["passage_audio"], "data": "!!!"}}
        self.assertEqual(self.client.post("/api/training/questions/batch", json=invalid).status_code, 422)
        invalid = {**payload, "passage_audio": {**payload["passage_audio"], "content_type": "text/html"}}
        self.assertEqual(self.client.post("/api/training/questions/batch", json=invalid).status_code, 422)
        invalid = {**payload, "section": "Reading"}
        self.assertEqual(self.client.post("/api/training/questions/batch", json=invalid).status_code, 400)
        with patch.object(training_api, "MAX_AUDIO_BYTES", 3):
            self.assertEqual(self.client.post("/api/training/questions/batch", json=payload).status_code, 422)
        payload["questions"][1]["knowledge_point_id"] = 999999
        self.assertEqual(self.client.post("/api/training/questions/batch", json=payload).status_code, 400)
        self.assertEqual(self.client.get("/api/training/passages").json(), [])
        self.assertEqual(self.client.get("/api/training/questions").json(), [])
        self.assertEqual(self.client.get("/api/training/passages/999/audio").status_code, 404)

    def test_audio_replacement_blocked_if_shared_passage_has_dialogue(self):
        payload = self.listening_batch()
        result = self.client.post("/api/training/questions/batch", json=payload).json()
        passage_id = result[0]["passage_id"]
        with training_db.connect() as connection:
            connection.execute(
                """INSERT INTO synthesis_prompt (
                       segment_type, reason, affective_context, code_mixing_pattern, history_length,
                       required_learner_error, question_id, l1_policy, gold_answer_required,
                       warm_up_component, knowledge_component_mastery, prompt
                   ) VALUES ('opening', 'n/a', 'none', 'EN', 4, 'n/a', ?,
                             'English only', 0, 'component', '{}', 'prompt')""",
                (result[0]["id"],),
            )
        response = self.client.post("/api/training/questions/batch", json={
            **payload, "passage_id": passage_id,
            "passage_audio": {**payload["passage_audio"], "data": base64.b64encode(b"new").decode("ascii")},
            "questions": [payload["questions"][0]],
        })
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.client.get(f"/api/training/passages/{passage_id}/audio").content,
                         b"recording\x00bytes\xff")

    def test_audio_only_passage_requires_transcript_for_synthesis(self):
        payload = self.listening_batch()
        result = self.client.post("/api/training/questions/batch", json=payload).json()
        params = {
            "question_id": result[0]["id"], "count": 2, "provider": "DeepSeek",
            "l1_policy": "English only", "mastery": {f"component-{i:02}": 0.0 for i in range(42)},
            "roster_confirmed": True, "mastery_change_on_correct": 0.1,
            "learner_errors": ["missed detail"], "segment_weights": {"item": 1},
            "reason_weights": {"A": 1}, "affect_weights": {"none": 1}, "history_weights": {"4": 1},
        }
        with patch.object(training_workflow, "call_provider") as provider:
            response = self.client.post("/api/training/dialogues/generate", json=params)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("transcript", response.json()["detail"])
        provider.assert_not_called()
        self.assertEqual(self.client.get("/api/training/dialogues").json(), [])
        updated = self.client.post("/api/training/questions/batch", json={
            "section": "Listening", "passage_id": result[0]["passage_id"],
            "passage": "A reviewed transcript.", "questions": [payload["questions"][0]],
        })
        self.assertEqual(updated.status_code, 201, updated.text)
        with patch.object(training_workflow, "call_provider", side_effect=self.fake_provider):
            generated = self.client.post("/api/training/dialogues/generate", json=params)
        self.assertEqual(generated.status_code, 200, generated.text)
        self.assertTrue(generated.json()["complete"], generated.text)

    def test_passage_audio_migration_preserves_existing_links(self):
        question_id = self.create_question("Reading", "Detail", "Existing text.")
        passage_id = self.client.get(f"/api/training/questions/{question_id}").json()["passage_id"]
        with training_db.connect() as connection:
            connection.executescript("""
                PRAGMA foreign_keys = OFF;
                DROP TRIGGER user_agent.question_passage_section_insert;
                DROP TRIGGER user_agent.question_passage_section_update;
                DROP TRIGGER user_agent.passage_section_matches_questions;
                DROP TRIGGER user_agent.passage_amount_after_question_insert;
                DROP TRIGGER user_agent.passage_amount_after_question_delete;
                DROP TRIGGER user_agent.passage_amount_after_question_update;
                CREATE TABLE user_agent.legacy_passages (
                    id INTEGER PRIMARY KEY, section TEXT NOT NULL, content TEXT NOT NULL
                );
                INSERT INTO user_agent.legacy_passages SELECT id, section, content FROM user_agent.passages;
                DROP TABLE user_agent.passages;
                ALTER TABLE user_agent.legacy_passages RENAME TO passages;
                PRAGMA foreign_keys = ON;
            """)
        training_db.initialize()
        training_db.initialize()
        question = self.client.get(f"/api/training/questions/{question_id}").json()
        self.assertEqual((question["passage_id"], question["passage"]), (passage_id, "Existing text."))
        with training_db.connect() as connection:
            columns = {row["name"]: row for row in connection.execute("PRAGMA user_agent.table_info(passages)")}
            self.assertFalse(columns["content"]["notnull"])
            self.assertEqual(columns["audio_data"]["type"], "BLOB")
            self.assertEqual(columns["difficulty"]["type"], "INTEGER")
            self.assertEqual(columns["context"]["type"], "TEXT")
            self.assertEqual(columns["amount"]["type"], "INTEGER")
            self.assertEqual(
                connection.execute(
                    "SELECT context FROM user_agent.passages WHERE id = ?", (passage_id,)
                ).fetchone()["context"],
                "practice",
            )
            self.assertEqual(
                connection.execute(
                    "SELECT amount FROM user_agent.passages WHERE id = ?", (passage_id,)
                ).fetchone()["amount"],
                1,
            )
            self.assertIsNone(connection.execute("PRAGMA user_agent.foreign_key_check").fetchone())

    def test_passage_difficulty_and_context_round_trip_and_validation(self):
        knowledge = self.client.post(
            "/api/training/knowledge",
            json={"name": "reading", "type": "knowledge"},
        ).json()
        question = {
            "section": "Reading",
            "question_type": "Detail",
            "passage": "A shared practice passage.",
            "difficulty": 4,
            "context": "practice",
            "question": "Where?",
            "option_a": "Park",
            "option_b": "Home",
            "option_c": "School",
            "option_d": "Office",
            "correct_answer": "A",
            "knowledge_point_id": knowledge["id"],
            "explanation": "The passage says park.",
            "verified": True,
        }
        created = self.client.post("/api/training/questions", json=question)
        self.assertEqual(created.status_code, 201, created.text)
        saved = created.json()
        self.assertEqual(saved["passage_difficulty"], 4)
        self.assertEqual(saved["passage_context"], "practice")
        passage = self.client.get(
            f"/api/training/passages/{saved['passage_id']}"
        ).json()
        self.assertEqual((passage["difficulty"], passage["context"]), (4, "practice"))

        updated_payload = {
            **question,
            "passage_id": saved["passage_id"],
            "passage": None,
            "difficulty": 8,
            "context": "mock",
        }
        updated = self.client.put(
            f"/api/training/questions/{saved['id']}", json=updated_payload
        )
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["passage_difficulty"], 8)
        self.assertEqual(updated.json()["passage_context"], "mock")
        cleared = self.client.put(
            f"/api/training/questions/{saved['id']}",
            json={**updated_payload, "difficulty": None, "context": None},
        )
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertIsNone(cleared.json()["passage_difficulty"])
        self.assertIsNone(cleared.json()["passage_context"])

        invalid_difficulty = {**question, "difficulty": 11}
        self.assertEqual(
            self.client.post("/api/training/questions", json=invalid_difficulty).status_code,
            422,
        )
        invalid_context = {**question, "context": "exam"}
        self.assertEqual(
            self.client.post("/api/training/questions", json=invalid_context).status_code,
            422,
        )

    def test_knowledge_list_is_ordered_by_numeric_id(self):
        with training_db.connect() as connection:
            connection.executemany(
                "INSERT INTO user_agent.knowledge_item (id, type, name) VALUES (?, 'knowledge', ?)",
                [(10, "Alpha"), (2, "Zulu"), (1, "Middle")],
            )
        response = self.client.get("/api/training/knowledge")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([item["id"] for item in response.json()], [1, 2, 10])

    def test_knowledge_mark_and_column_order(self):
        response = self.client.post(
            "/api/training/knowledge",
            json={
                "type": "strategy",
                "category": "Grammar",
                "name": "check tense",
                "description": "Review verb tense before answering.",
                "mark": "review",
                "difficulty": 3,
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["category"], "Grammar")
        self.assertEqual(response.json()["description"], "Review verb tense before answering.")
        self.assertEqual(response.json()["mark"], "review")
        self.assertEqual(response.json()["difficulty"], 3)

        with training_db.connect() as connection:
            columns = [row["name"] for row in connection.execute(
                "PRAGMA user_agent.table_info(knowledge_item)"
            )]
        self.assertEqual(
            columns, ["id", "type", "category", "name", "description", "mark", "difficulty"]
        )

    def test_chinese_knowledge_and_question_round_trip(self):
        knowledge = {
            "type": "knowledge", "category": "语法", "name": "時態",
            "description": "识别时间线索。\n例如：昨天", "mark": "重点",
        }
        response = self.client.post("/api/training/knowledge", json=knowledge)
        self.assertEqual(response.status_code, 201, response.text)
        knowledge_id = response.json()["id"]
        listed = self.client.get("/api/training/knowledge").json()
        self.assertEqual({key: listed[0][key] for key in knowledge}, knowledge)

        question = {
            "section": "Reading", "question_type": "阅读理解",
            "passage": "小明说：“你好！”\n第二行", "question": "故事发生在哪里？",
            "option_a": "学校", "option_b": "公园", "option_c": "圖書館", "option_d": "家里",
            "correct_answer": "B", "knowledge_point_id": knowledge_id,
            "explanation": "根据文章，答案是公园。", "verified": True,
        }
        response = self.client.post("/api/training/questions", json=question)
        self.assertEqual(response.status_code, 201, response.text)
        saved = self.client.get(f"/api/training/questions/{response.json()['id']}").json()
        self.assertEqual({key: saved[key] for key in question if key != "verified"},
                         {key: value for key, value in question.items() if key != "verified"})
        self.assertEqual(saved["exam_point"], knowledge["name"])
        self.assertGreater(saved["question_type_id"], 0)

    def test_questions_share_passage_but_keep_their_own_type(self):
        passage_text = "A shared reading passage."
        first_id = self.create_question("Reading", "Detail", passage_text)
        first = self.client.get(f"/api/training/questions/{first_id}").json()
        second_id = self.create_question(
            "Reading", "Inference", passage_id=first["passage_id"]
        )
        second = self.client.get(f"/api/training/questions/{second_id}").json()

        self.assertEqual(first["passage"], passage_text)
        self.assertEqual(second["passage"], passage_text)
        self.assertEqual(first["passage_id"], second["passage_id"])
        self.assertEqual((first["section"], first["question_type"]), ("Reading", "Detail"))
        self.assertEqual((second["section"], second["question_type"]), ("Reading", "Inference"))
        self.assertNotEqual(first["question_type_id"], second["question_type_id"])
        passage_details = self.client.get(
            f"/api/training/passages/{first['passage_id']}"
        )
        self.assertEqual(passage_details.status_code, 200, passage_details.text)
        self.assertEqual(passage_details.json()["question_count"], 2)
        self.assertEqual(
            [question["id"] for question in passage_details.json()["questions"]],
            [first_id, second_id],
        )
        self.assertEqual(
            passage_details.json()["questions"][0]["question"], first["question"]
        )
        self.assertEqual(
            training_workflow.exam_item(second)["passage"],
            passage_text,
        )
        passages = self.client.get("/api/training/passages").json()
        self.assertEqual(len(passages), 1)
        self.assertEqual(passages[0]["content"], passage_text)
        self.assertEqual(
            self.client.get("/api/training/passages/999999").status_code, 404
        )

        updated_payload = {
            "section": second["section"],
            "question_type": second["question_type"],
            "passage_id": second["passage_id"],
            "passage": "Updated shared passage.",
            "question": second["question"],
            "option_a": second["option_a"],
            "option_b": second["option_b"],
            "option_c": second["option_c"],
            "option_d": second["option_d"],
            "correct_answer": second["correct_answer"],
            "knowledge_point_id": second["knowledge_point_id"],
            "explanation": second["explanation"],
            "additional_knowledge_ids": second["additional_knowledge_ids"],
            "verified": True,
        }
        updated = self.client.put(
            f"/api/training/questions/{second_id}", json=updated_payload
        )
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(
            self.client.get(f"/api/training/questions/{first_id}").json()["passage"],
            "Updated shared passage.",
        )

    def test_batch_creates_questions_with_one_shared_passage(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "reading", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "Detail", "question": "Where?", "option_a": "Park",
            "option_b": "Home", "option_c": "School", "option_d": "Office",
            "correct_answer": "A", "knowledge_point_id": knowledge["id"],
            "explanation": "The passage says park.", "verified": True,
        }
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Reading", "passage": "A shared passage.",
            "difficulty": 6, "context": "practice",
            "questions": [item, {**item, "question_type": "Inference", "question": "Why?"}],
        })
        self.assertEqual(response.status_code, 201, response.text)
        saved = response.json()
        self.assertEqual(len(saved), 2)
        self.assertNotEqual(saved[0]["id"], saved[1]["id"])
        self.assertEqual(saved[0]["passage_id"], saved[1]["passage_id"])
        self.assertEqual([row["question_type"] for row in saved], ["Detail", "Inference"])
        self.assertEqual(len(self.client.get("/api/training/passages").json()), 1)
        passage = self.client.get(f"/api/training/passages/{saved[0]['passage_id']}").json()
        self.assertEqual((passage["difficulty"], passage["context"]), (6, "practice"))
        additional = self.client.post("/api/training/questions/batch", json={
            "section": "Reading", "passage_id": saved[0]["passage_id"],
            "questions": [{**item, "question_type": "Inference"}],
        })
        self.assertEqual(additional.status_code, 201, additional.text)
        self.assertEqual(additional.json()[0]["passage_id"], saved[0]["passage_id"])
        self.assertEqual(len(self.client.get("/api/training/passages").json()), 1)
        passage = self.client.get(
            f"/api/training/passages/{saved[0]['passage_id']}"
        ).json()
        self.assertEqual((passage["difficulty"], passage["context"]), (6, "practice"))
        self.assertEqual(passage["amount"], 3)

        removed = self.client.delete(
            f"/api/training/questions/{additional.json()[0]['id']}"
        )
        self.assertEqual(removed.status_code, 200, removed.text)
        passage = self.client.get(
            f"/api/training/passages/{saved[0]['passage_id']}"
        ).json()
        self.assertEqual(passage["amount"], 2)

    def test_passage_amount_tracks_question_reassignment(self):
        first_id = self.create_question("Reading", "Detail", "First passage.")
        second_id = self.create_question("Reading", "Inference", "Second passage.")
        first = self.client.get(f"/api/training/questions/{first_id}").json()
        second = self.client.get(f"/api/training/questions/{second_id}").json()

        moved = self.client.put(
            f"/api/training/questions/{second_id}",
            json={
                "section": second["section"],
                "question_type": second["question_type"],
                "passage_id": first["passage_id"],
                "passage": None,
                "question": second["question"],
                "option_a": second["option_a"],
                "option_b": second["option_b"],
                "option_c": second["option_c"],
                "option_d": second["option_d"],
                "correct_answer": second["correct_answer"],
                "knowledge_point_id": second["knowledge_point_id"],
                "explanation": second["explanation"],
                "additional_knowledge_ids": second["additional_knowledge_ids"],
                "verified": True,
            },
        )
        self.assertEqual(moved.status_code, 200, moved.text)
        self.assertEqual(
            self.client.get(
                f"/api/training/passages/{first['passage_id']}"
            ).json()["amount"],
            2,
        )
        self.assertEqual(
            self.client.get(
                f"/api/training/passages/{second['passage_id']}"
            ).json()["amount"],
            0,
        )

    def test_batch_rolls_back_passage_and_questions_on_later_failure(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "reading", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "Detail", "question": "Where?", "option_a": "Park",
            "option_b": "Home", "option_c": "School", "option_d": "Office",
            "correct_answer": "A", "knowledge_point_id": knowledge["id"],
            "explanation": "The passage says park.", "verified": True,
        }
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Reading", "passage": "A passage not to be saved.",
            "questions": [item, {**item, "knowledge_point_id": 999999}],
        })
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Question 2", response.json()["detail"])
        self.assertEqual(self.client.get("/api/training/questions").json(), [])
        self.assertEqual(self.client.get("/api/training/passages").json(), [])
        self.assertEqual(self.client.get("/api/training/question-types").json(), [])

    def test_batch_validates_all_questions_before_writing(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "grammar", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "grammar", "question": "Choose a verb.", "option_a": "A",
            "option_b": "B", "option_c": "C", "option_d": "D", "correct_answer": "A",
            "knowledge_point_id": knowledge["id"], "explanation": "A is correct.",
            "verified": True,
        }
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Language Form and Meaning",
            "questions": [item, {**item, "verified": False}],
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/training/questions").json(), [])
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Language Form and Meaning", "questions": [item],
        })
        self.assertEqual(response.status_code, 201, response.text)
        self.assertIsNotNone(response.json()[0]["passage_id"])
        self.assertIsNone(response.json()[0]["passage"])

    def test_batch_grammar_questions_share_passage(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "grammar", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "grammar", "question": "Choose a verb.", "option_a": "A",
            "option_b": "B", "option_c": "C", "option_d": "D", "correct_answer": "A",
            "knowledge_point_id": knowledge["id"], "explanation": "A is correct.",
            "verified": True,
        }
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Language Form and Meaning", "questions": [item, item],
        })
        self.assertEqual(response.status_code, 201, response.text)
        first, second = response.json()
        self.assertIsNotNone(first["passage_id"])
        self.assertIsNotNone(second["passage_id"])
        self.assertEqual(first["passage_id"], second["passage_id"])
        self.assertEqual(len(self.client.get("/api/training/passages").json()), 1)

    def test_verified_questions_allow_optional_explanations(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "grammar", "type": "knowledge"}
        ).json()
        item = {
            "question_type": "grammar", "question": "Choose a verb.", "option_a": "A",
            "option_b": "B", "option_c": "C", "option_d": "D", "correct_answer": "A",
            "knowledge_point_id": knowledge["id"], "verified": True,
        }
        single = self.client.post("/api/training/questions", json={
            "section": "Language Form and Meaning", **item,
        })
        self.assertEqual(single.status_code, 201, single.text)
        self.assertEqual(single.json()["explanation"], "")

        batch = self.client.post("/api/training/questions/batch", json={
            "section": "Language Form and Meaning",
            "questions": [{**item, "explanation": ""}, {**item, "explanation": "A is correct."}],
        })
        self.assertEqual(batch.status_code, 201, batch.text)
        self.assertEqual([q["explanation"] for q in batch.json()], ["", "A is correct."])

        updated = self.client.put(f"/api/training/questions/{single.json()['id']}", json={
            "section": "Language Form and Meaning", **item, "explanation": "   ",
        })
        self.assertEqual(updated.status_code, 200, updated.text)
        self.assertEqual(updated.json()["explanation"], "")

        unreviewed = self.client.post("/api/training/questions", json={
            "section": "Language Form and Meaning", **item, "verified": False,
        })
        self.assertEqual(unreviewed.status_code, 422)

    def test_unreviewed_draft_requires_review_before_synthesis(self):
        knowledge = self.client.post(
            "/api/training/knowledge", json={"name": "grammar", "type": "knowledge"}
        ).json()
        draft = {
            "section": "Language Form and Meaning", "question_type": "grammar",
            "question": "Choose a verb.", "option_a": "A", "option_b": "B",
            "option_c": "C", "option_d": "D", "correct_answer": "A",
            "knowledge_point_id": knowledge["id"], "explanation": "",
        }
        response = self.client.post("/api/training/question-drafts", json=draft)
        self.assertEqual(response.status_code, 201, response.text)
        saved = response.json()
        self.assertEqual(saved["verified"], 0)
        self.assertEqual(saved["explanation"], "")
        self.assertIsNotNone(saved["passage_id"])
        params = {
            "question_id": saved["id"], "count": 2, "provider": "DeepSeek",
            "l1_policy": "English only", "mastery": {f"component-{i:02}": 0.0 for i in range(42)},
            "roster_confirmed": True, "mastery_change_on_correct": 0.1,
            "learner_errors": ["missed detail"], "segment_weights": {"item": 1},
            "reason_weights": {"A": 1}, "affect_weights": {"none": 1}, "history_weights": {"4": 1},
        }
        with patch.object(training_workflow, "call_provider") as provider:
            response = self.client.post("/api/training/dialogues/generate", json=params)
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("Review", response.json()["detail"])
        provider.assert_not_called()
        reviewed = self.client.put(f"/api/training/questions/{saved['id']}", json={
            **draft, "passage_id": saved["passage_id"],
            "explanation": "A is correct; the other options are incorrect.", "verified": True,
        })
        self.assertEqual(reviewed.status_code, 200, reviewed.text)
        self.assertEqual(reviewed.json()["verified"], 1)

    def test_grammar_questions_can_share_an_existing_passage(self):
        first_id = self.create_question()
        first = self.client.get(f"/api/training/questions/{first_id}").json()
        second_id = self.create_question(passage_id=first["passage_id"])
        second = self.client.get(f"/api/training/questions/{second_id}").json()
        self.assertEqual(first["passage_id"], second["passage_id"])

    def test_batch_existing_passage_change_rolls_back_on_failure(self):
        question_id = self.create_question("Reading", "Detail", "Original passage.")
        original = self.client.get(f"/api/training/questions/{question_id}").json()
        item = {
            "question_type": "Detail", "question": "Where?", "option_a": "Park",
            "option_b": "Home", "option_c": "School", "option_d": "Office",
            "correct_answer": "A", "knowledge_point_id": original["knowledge_point_id"],
            "explanation": "The passage says park.", "verified": True,
        }
        response = self.client.post("/api/training/questions/batch", json={
            "section": "Reading", "passage_id": original["passage_id"],
            "passage": "Changed passage.",
            "questions": [item, {**item, "knowledge_point_id": 999999}],
        })
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(
            self.client.get(f"/api/training/questions/{question_id}").json()["passage"],
            "Original passage.",
        )
        self.assertEqual(len(self.client.get("/api/training/questions").json()), 1)

    def test_passage_update_is_blocked_when_a_linked_question_has_dialogue(self):
        first_id = self.create_question("Reading", "Detail", "Shared passage.")
        first = self.client.get(f"/api/training/questions/{first_id}").json()
        second_id = self.create_question(
            "Reading", "Inference", passage_id=first["passage_id"]
        )
        second = self.client.get(f"/api/training/questions/{second_id}").json()
        with training_db.connect() as connection:
            connection.execute(
                """INSERT INTO synthesis_prompt (
                       segment_type, reason, affective_context, code_mixing_pattern,
                       history_length, required_learner_error, question_id, scenario,
                       item_position, l1_policy, learner_name, gold_answer_required,
                       warm_up_component, knowledge_component_mastery, session_context,
                       prompt, dialogue
                   ) VALUES (
                       'opening', 'n/a', 'none', 'EN', 4, 'n/a', ?, NULL, NULL,
                       'English only', NULL, 0, 'component', '{}', NULL, 'prompt', NULL
                   )""",
                (first_id,),
            )
        update_payload = {
            "section": second["section"],
            "question_type": second["question_type"],
            "passage_id": second["passage_id"],
            "passage": "Must remain unchanged.",
            "question": second["question"],
            "option_a": second["option_a"],
            "option_b": second["option_b"],
            "option_c": second["option_c"],
            "option_d": second["option_d"],
            "correct_answer": second["correct_answer"],
            "knowledge_point_id": second["knowledge_point_id"],
            "explanation": second["explanation"],
            "additional_knowledge_ids": second["additional_knowledge_ids"],
            "verified": True,
        }
        response = self.client.put(
            f"/api/training/questions/{second_id}", json=update_payload
        )
        self.assertEqual(response.status_code, 409)
        self.assertIn("referenced by a dialogue", response.json()["detail"])
        self.assertEqual(
            self.client.get(f"/api/training/questions/{first_id}").json()["passage"],
            "Shared passage.",
        )

    def test_grammar_question_gets_a_passage_and_keeps_its_section(self):
        question_id = self.create_question()
        question = self.client.get(f"/api/training/questions/{question_id}").json()
        self.assertEqual(question["section"], "Language Form and Meaning")
        self.assertIsNotNone(question["passage_id"])
        self.assertIsNone(question["passage"])

    def test_question_cannot_link_to_passage_in_another_section(self):
        passage_question_id = self.create_question("Reading", "Detail", "Reading passage.")
        passage_id = self.client.get(
            f"/api/training/questions/{passage_question_id}"
        ).json()["passage_id"]
        knowledge = self.client.post(
            "/api/training/knowledge",
            json={"name": "listening point", "type": "knowledge"},
        ).json()
        response = self.client.post("/api/training/questions", json={
            "section": "Listening", "question_type": "Detail",
            "passage_id": passage_id, "passage": None,
            "question": "What did the speaker say?", "option_a": "A", "option_b": "B",
            "option_c": "C", "option_d": "D", "correct_answer": "A",
            "knowledge_point_id": knowledge["id"], "explanation": "From the recording.",
            "verified": True,
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("Passage section must match", response.json()["detail"])

    def test_question_passage_migration_preserves_rows_without_merging(self):
        first_id = self.create_question(passage="Legacy shared-looking passage.")
        second_id = self.create_question(passage="Legacy shared-looking passage.")
        empty_id = self.create_question()
        with training_db.connect() as connection:
            connection.execute("DROP TRIGGER question_passage_section_insert")
            connection.execute("DROP TRIGGER question_passage_section_update")
            connection.execute("DROP TRIGGER passage_section_matches_questions")
            connection.execute("DROP TRIGGER question_passage_required_insert")
            connection.execute("DROP TRIGGER question_passage_required_update")
            connection.execute("DROP TRIGGER passage_amount_after_question_insert")
            connection.execute("DROP TRIGGER passage_amount_after_question_delete")
            connection.execute("DROP TRIGGER passage_amount_after_question_update")
            connection.execute("UPDATE user_agent.questions SET passage_id = NULL")
            connection.execute("ALTER TABLE user_agent.questions DROP COLUMN passage_id")
            connection.execute("DROP TABLE user_agent.passages")
            connection.execute("ALTER TABLE user_agent.questions ADD COLUMN passage TEXT")
            connection.execute(
                """UPDATE user_agent.questions SET passage = ?
                   WHERE id IN (?, ?)""",
                ("Legacy shared-looking passage.", first_id, second_id),
            )

        training_db.initialize()
        first = self.client.get(f"/api/training/questions/{first_id}").json()
        second = self.client.get(f"/api/training/questions/{second_id}").json()
        empty = self.client.get(f"/api/training/questions/{empty_id}").json()
        with training_db.connect() as connection:
            columns = [
                row["name"] for row in connection.execute(
                    "PRAGMA user_agent.table_info(questions)"
                )
            ]
        self.assertNotIn("passage", columns)
        self.assertIn("passage_id", columns)
        self.assertEqual(first["passage"], "Legacy shared-looking passage.")
        self.assertEqual(second["passage"], "Legacy shared-looking passage.")
        self.assertNotEqual(first["passage_id"], second["passage_id"])
        self.assertIsNotNone(empty["passage_id"])
        self.assertIsNone(empty["passage"])

    def test_question_type_options_are_listed_from_catalog(self):
        with training_db.connect() as connection:
            connection.executemany(
                """INSERT INTO user_agent.question_type (section, type)
                   VALUES (?, ?)""",
                [
                    ("Reading", "Inference"),
                    ("Listening", "Detail"),
                    ("Reading", "Detail"),
                ],
            )

        response = self.client.get("/api/training/question-types")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [
            {"section": "Listening", "type": "Detail"},
            {"section": "Reading", "type": "Inference"},
            {"section": "Reading", "type": "Detail"},
        ])

    def test_question_analysis_filters_candidates_and_validates_model_selection(self):
        with training_db.connect() as connection:
            connection.execute(
                "INSERT INTO user_agent.question_type (id, section, type) VALUES (10, 'Reading', 'Detail')"
            )
            connection.execute(
                "INSERT INTO user_agent.question_type (id, section, type) VALUES (11, 'Listening', 'Inference')"
            )
            connection.execute(
                """INSERT INTO user_agent.knowledge_item (id, type, category, name)
                   VALUES (20, 'strategy', 'Reading', 'Find details')"""
            )
            connection.execute(
                """INSERT INTO user_agent.knowledge_item (id, type, category, name)
                   VALUES (21, 'strategy', 'Listening', 'Listen for details')"""
            )
        runtime = Mock()
        runtime.analyze_question.return_value = json.dumps({
            "question_type_id": 10, "knowledge_point_ids": [20], "correct_answer": " A. Park ",
        })
        self.client.app.state.ocr_runtime = runtime
        response = self.client.post("/api/training/question-analysis", json={
            "section": "Reading", "question": "Where did she go? A. Park B. Home",
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["question_type"]["id"], 10)
        self.assertEqual([point["id"] for point in response.json()["knowledge_points"]], [20])
        self.assertEqual(response.json()["correct_answer"], "A. Park")
        prompt = runtime.analyze_question.call_args.args[0]
        self.assertIn("Find details", prompt)
        self.assertIn("correct_answer", prompt)
        self.assertNotIn("Listen for details", prompt)
        self.assertNotIn("Inference", prompt)
        for invalid in (
            '{"question_type_id":11,"knowledge_point_ids":[20],"correct_answer":"A"}',
            '{"question_type_id":10,"knowledge_point_ids":[21],"correct_answer":"A"}',
            '{"question_type_id":10,"knowledge_point_ids":[20,20],"correct_answer":"A"}',
            '{"question_type_id":10,"knowledge_point_ids":[true],"correct_answer":"A"}',
            '{"question_type_id":10,"knowledge_point_ids":[],"correct_answer":""}',
            '{"question_type_id":10,"knowledge_point_ids":[],"correct_answer":42}',
            '{"question_type_id":10,"knowledge_point_ids":[]}',
            "not JSON",
        ):
            runtime.analyze_question.return_value = invalid
            self.assertEqual(self.client.post("/api/training/question-analysis", json={
                "section": "Reading", "question": "Where did she go?",
            }).status_code, 502)
        runtime.analyze_question.return_value = '{"question_type_id":10,"knowledge_point_ids":[],"correct_answer":null}'
        response = self.client.post("/api/training/question-analysis", json={
            "section": "Reading", "question": "Where did she go?",
        })
        self.assertEqual(response.json()["knowledge_points"], [])
        self.assertIsNone(response.json()["correct_answer"])

    def test_question_analysis_grammar_category_and_missing_candidates(self):
        with training_db.connect() as connection:
            connection.execute(
                """INSERT INTO user_agent.question_type (id, section, type)
                   VALUES (10, 'Language Form and Meaning', 'Verb form')"""
            )
            connection.execute(
                """INSERT INTO user_agent.knowledge_item (id, type, category, name)
                   VALUES (20, 'knowledge', 'grammar', 'Past tense')"""
            )
        runtime = Mock()
        runtime.analyze_question.return_value = '{"question_type_id":10,"knowledge_point_ids":[20],"correct_answer":"B. went"}'
        self.client.app.state.ocr_runtime = runtime
        response = self.client.post("/api/training/question-analysis", json={
            "section": "Language Form and Meaning", "question": "She went home.",
        })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["knowledge_points"][0]["name"], "Past tense")
        runtime.reset_mock()
        response = self.client.post("/api/training/question-analysis", json={
            "section": "Reading", "question": "A question",
        })
        self.assertEqual(response.status_code, 400)
        runtime.analyze_question.assert_not_called()
        with training_db.connect() as connection:
            connection.execute(
                "INSERT INTO user_agent.question_type (section, type) VALUES ('Reading', 'Detail')"
            )
        response = self.client.post("/api/training/question-analysis", json={
            "section": "Reading", "question": "A question",
        })
        self.assertEqual(response.status_code, 400)
        self.assertIn("No knowledge points", response.json()["detail"])
        runtime.analyze_question.assert_not_called()
        self.assertEqual(self.client.post("/api/training/question-analysis", json={
            "section": "Reading", "question": "   ",
        }).status_code, 422)

    def test_question_type_mapping_is_shared_and_updates(self):
        question_id = self.create_question()
        second_question_id = self.create_question()
        with training_db.connect() as connection:
            initial_ids = [
                row["question_type_id"] for row in connection.execute(
                    """SELECT question_type_id FROM user_agent.question_type_mapping
                       WHERE question_id IN (?, ?) ORDER BY question_id""",
                    (question_id, second_question_id),
                )
            ]
            self.assertEqual(len(initial_ids), 2)
            self.assertEqual(initial_ids[0], initial_ids[1])
            self.assertEqual(connection.execute(
                """SELECT COUNT(*) FROM user_agent.question_type
                   WHERE section = ? AND type = ?""",
                ("Language Form and Meaning", "grammar"),
            ).fetchone()[0], 1)

        updated = {
            "section": "Reading", "question_type": "comprehension", "passage": "",
            "question": "She ___ to the park yesterday.", "option_a": "go", "option_b": "went",
            "option_c": "gone", "option_d": "going", "correct_answer": "B",
            "knowledge_point_id": self.client.post(
                "/api/training/knowledge", json={"name": "reading", "type": "knowledge"}
            ).json()["id"],
            "explanation": "Read the passage.", "verified": True,
        }
        response = self.client.put(f"/api/training/questions/{question_id}", json=updated)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["section"], "Reading")
        self.assertEqual(response.json()["question_type"], "comprehension")
        with training_db.connect() as connection:
            row = connection.execute(
                """SELECT qt.section, qt.type
                   FROM user_agent.question_type_mapping AS mapping
                   JOIN user_agent.question_type AS qt ON qt.id = mapping.question_type_id
                   WHERE mapping.question_id = ?""",
                (question_id,),
            ).fetchone()
        self.assertEqual((row["section"], row["type"]), ("Reading", "comprehension"))

    def test_question_type_migration_backfills_existing_questions(self):
        question_id = self.create_question()
        with training_db.connect() as connection:
            connection.execute(
                "DELETE FROM user_agent.question_type_mapping WHERE question_id = ?",
                (question_id,),
            )
            connection.execute(
                """DELETE FROM user_agent.question_type
                   WHERE section = ? AND type = ?""",
                ("Language Form and Meaning", "grammar"),
            )

        training_db.initialize()
        with training_db.connect() as connection:
            row = connection.execute(
                """SELECT qt.section, qt.type
                   FROM user_agent.question_type_mapping AS mapping
                   JOIN user_agent.question_type AS qt ON qt.id = mapping.question_type_id
                   WHERE mapping.question_id = ?""",
                (question_id,),
            ).fetchone()
        self.assertEqual((row["section"], row["type"]),
                         ("Language Form and Meaning", "grammar"))

    def test_question_type_migration_adds_description_column(self):
        question_id = self.create_question()
        with training_db.connect() as connection:
            connection.execute(
                "DELETE FROM user_agent.question_type_mapping WHERE question_id = ?",
                (question_id,),
            )
            connection.executescript("""
                DROP TABLE user_agent.question_type;
                CREATE TABLE user_agent.question_type (
                    id INTEGER PRIMARY KEY,
                    section TEXT NOT NULL,
                    type TEXT NOT NULL,
                    UNIQUE (section, type)
                );
                INSERT INTO user_agent.question_type (section, type)
                VALUES ('Language Form and Meaning', 'grammar');
            """)

        training_db.initialize()
        with training_db.connect() as connection:
            columns = [
                row["name"] for row in connection.execute(
                    "PRAGMA user_agent.table_info(question_type)"
                )
            ]
            row = connection.execute(
                """SELECT qt.section, qt.type, qt.description
                   FROM user_agent.question_type_mapping AS mapping
                   JOIN user_agent.question_type AS qt ON qt.id = mapping.question_type_id
                   WHERE mapping.question_id = ?""",
                (question_id,),
            ).fetchone()
        self.assertIn("description", columns)
        self.assertEqual((row["section"], row["type"], row["description"]),
                         ("Language Form and Meaning", "grammar", None))

    def test_knowledge_schema_migration_preserves_existing_rows(self):
        knowledge = self.client.post(
            "/api/training/knowledge",
            json={"type": "knowledge", "name": "past tense"},
        ).json()
        self.create_question()
        with training_db.connect() as connection:
            connection.executescript("""
                PRAGMA user_agent.foreign_keys = OFF;
                CREATE TABLE user_agent.knowledge_item_legacy (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL CHECK(type IN ('knowledge', 'strategy')),
                    description TEXT
                );
                INSERT INTO user_agent.knowledge_item_legacy (id, name, type, description)
                    SELECT id, name, type, description FROM user_agent.knowledge_item;
                DROP TABLE user_agent.knowledge_item;
                ALTER TABLE user_agent.knowledge_item_legacy RENAME TO knowledge_item;
                PRAGMA user_agent.foreign_keys = ON;
            """)

        training_db.initialize()
        with training_db.connect() as connection:
            columns = [row["name"] for row in connection.execute(
                "PRAGMA user_agent.table_info(knowledge_item)"
            )]
            row = connection.execute(
                """SELECT type, category, name, mark, difficulty
                   FROM user_agent.knowledge_item WHERE id = ?""",
                (knowledge["id"],),
            ).fetchone()
        self.assertEqual(
            columns, ["id", "type", "category", "name", "description", "mark", "difficulty"]
        )
        self.assertEqual(dict(row), {
            "type": "knowledge", "category": None, "name": "past tense", "mark": None,
            "difficulty": None,
        })

    @staticmethod
    def fake_provider(connection, provider, model, messages, json_output=False):
        if not json_output:
            return "glm-test", "答案是 B，went。昨天表示过去。😄"
        data = json.loads(messages[1]["content"])
        turns = [{"role": "assistant" if i % 2 == 0 else "master", "text": f"Turn {i}"}
                 for i in range(data["history_length"])]
        result = {
            "exam_item": data["exam_item"], "dialogue_history": turns,
            "move_labels": {"move_type": "Q", "move_status": "N", "context_tag": "n/a"},
            "reason": data["reason"], "affective_context": data["affective_context"],
            "suggested_moves": ["Correct Response"] if data["gold_answer_required"] else ["Prompt"],
            "evidence_note": "jump_intent=continue; The last learner turn asks a question.",
        }
        return "deepseek-test", json.dumps(result)

    def test_pipeline_and_protected_relationships(self):
        question_id = self.create_question()
        params = {
            "question_id": question_id, "count": 2, "provider": "DeepSeek",
            "l1_policy": "Chinese scaffolding allowed", "learner_name": "Leo",
            "mastery": {f"component-{i:02}": 0.0 for i in range(42)}, "roster_confirmed": True,
            "mastery_change_on_correct": 0.1,
            "learner_errors": ["confuses went and gone"], "segment_weights": {"item": 1},
            "reason_weights": {"A": 1}, "affect_weights": {"none": 1}, "history_weights": {"4": 1},
        }
        with patch.object(training_workflow, "call_provider", side_effect=self.fake_provider):
            generated = self.client.post("/api/training/dialogues/generate", json=params)
            self.assertEqual(generated.status_code, 200, generated.text)
            self.assertTrue(generated.json()["complete"], generated.text)
            dialogue_id = generated.json()["results"][1]["id"]
            saved = self.client.get("/api/training/dialogues").json()
            opening = next(row for row in saved if row["segment_type"] == "opening")
            opening_inputs = json.loads(json.loads(opening["prompt"])[1]["content"])
            self.assertIsNone(opening_inputs["exam_item"])
            self.assertEqual(self.client.delete(f"/api/training/questions/{question_id}").status_code, 409)
            response = self.client.post("/api/training/references/generate", json={
                "dialogue_ids": [dialogue_id], "provider": "GLM",
            })
        self.assertTrue(response.json()["complete"], response.text)
        reference_id = response.json()["results"][0]["id"]
        with patch.object(training_workflow, "call_provider", side_effect=HTTPException(502, "Provider failed")):
            failed = self.client.post("/api/training/references/generate", json={
                "dialogue_ids": [dialogue_id], "provider": "GLM",
            })
        self.assertFalse(failed.json()["complete"])
        self.assertEqual(self.client.get("/api/training/references").json()[0]["response"],
                         "答案是 B，went。昨天表示过去。😄")
        entry = {
            "reference_response_id": reference_id, "sample_id": "LF013_S01", "exam_id": "LF013",
            "split": "train", "score_band": "650-700 / A2-B1", "age_band": 11,
            "correct_rationale": "Yesterday is a past-time signal.",
            "distractor_rationale": "The other forms are not simple past.", "gold_moves": ["Correct Response"],
            "last_student_move": {"move_type": "Q", "move_status": "N", "context_tag": "n/a"},
            "teacher_taxonomy_labels": ["Correct Response"],
        }
        preview = self.client.post("/api/training/base-entries/preview", json=entry)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual(preview.json()["dialogue_history"][0]["role"], "teacher")
        saved = self.client.post("/api/training/base-entries", json=entry)
        self.assertEqual(saved.status_code, 201, saved.text)
        self.assertEqual(self.client.post("/api/training/base-entries", json=entry).status_code, 409)
        self.assertEqual(self.client.delete(f"/api/training/references/{reference_id}").status_code, 409)
        lora = self.client.get("/api/training/lora/preview/LF013_S01").json()
        grpo = self.client.get("/api/training/grpo/preview/LF013_S01").json()
        self.assertEqual(lora["messages"][:2], grpo["prompt"])
        self.assertEqual(lora["messages"][2]["content"], "答案是 B，went。昨天表示过去。😄")
        self.assertNotIn("Correct answer", grpo["prompt"][1]["content"])
        self.assertEqual(grpo["hidden"]["exam_item"]["correct_answer_text"], "went")
        self.assertEqual(grpo["hidden"]["gold_moves"], ["2 Correct Response"])
        self.assertEqual(grpo["hidden"]["history_length_band"], "short: 4")
        for kind in ("lora", "grpo"):
            result = self.client.post(f"/api/training/{kind}/generate", json={"sample_ids": ["LF013_S01"]})
            self.assertTrue(result.json()["complete"], result.text)
            records = self.client.get(f"/api/training/{kind}/records").json()
            self.assertEqual(len(records), 1)
            if kind == "lora":
                self.assertEqual(json.loads(records[0]["messages"])[2]["content"],
                                 "答案是 B，went。昨天表示过去。😄")
        self.assertEqual(self.client.delete("/api/training/base-entries/LF013_S01").status_code, 409)

    def test_invalid_inputs_are_not_saved(self):
        question_id = self.create_question()
        response = self.client.post("/api/training/dialogues/generate", json={
            "question_id": question_id, "provider": "DeepSeek", "l1_policy": "English only",
            "mastery": {"one": 0}, "roster_confirmed": True, "mastery_change_on_correct": 0.1,
        })
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/api/training/dialogues").json(), [])
        self.assertEqual(self.client.get("/api/training/questions/999").status_code, 404)

    def test_incompatible_sampling_is_rejected_before_provider_call(self):
        question_id = self.create_question()
        params = {
            "question_id": question_id, "count": 2, "provider": "DeepSeek", "l1_policy": "English only",
            "mastery": {f"component-{i:02}": 0.0 for i in range(42)}, "roster_confirmed": True,
            "mastery_change_on_correct": 0.1, "learner_errors": ["confuses went and gone"],
            "segment_weights": {"item": 1}, "reason_weights": {"B": 1}, "history_weights": {"4": 1},
        }
        with patch.object(training_workflow, "call_provider") as provider:
            response = self.client.post("/api/training/dialogues/generate", json=params)
        self.assertEqual(response.status_code, 400)
        self.assertIn("long-history", response.json()["detail"])
        provider.assert_not_called()
        self.assertEqual(self.client.get("/api/training/dialogues").json(), [])

    def test_completed_item_updates_mastery_and_allows_post_item(self):
        question_id = self.create_question()
        observed = []

        def fake_provider(connection, provider, model, messages, json_output=False):
            data = json.loads(messages[1]["content"])
            observed.append(data)
            _, raw = self.fake_provider(connection, provider, model, messages, json_output)
            result = json.loads(raw)
            if data["segment_type"] == "item":
                result["move_labels"] = {"move_type": "A", "move_status": "A", "context_tag": "n/a"}
            return "deepseek-test", json.dumps(result)

        def choose(weights, valid):
            if "opening" in valid:
                return "post_item" if "post_item" in valid else "item"
            return next(key for key in valid if weights.get(key, 0) > 0)

        mastery = {"simple past": 0.0, **{f"component-{i:02}": 0.0 for i in range(41)}}
        params = {
            "question_id": question_id, "count": 3, "provider": "DeepSeek",
            "l1_policy": "English only", "mastery": mastery, "roster_confirmed": True,
            "learner_errors": ["confuses went and gone"], "mastery_change_on_correct": 0.2,
            "segment_weights": {"item": 1, "post_item": 1}, "reason_weights": {"D": 1},
            "affect_weights": {"none": 1}, "history_weights": {"4": 1},
        }
        with patch.object(training_workflow, "call_provider", side_effect=fake_provider), \
                patch.object(training_workflow, "draw", side_effect=choose):
            response = self.client.post("/api/training/dialogues/generate", json=params)
        self.assertTrue(response.json()["complete"], response.text)
        self.assertEqual([x["segment_type"] for x in observed], ["opening", "item", "post_item"])
        self.assertEqual(observed[1]["knowledge_component_mastery"]["simple past"], 0.0)
        self.assertEqual(observed[2]["knowledge_component_mastery"]["simple past"], 0.2)
        self.assertIn("jump intent: continue", observed[2]["session_context"])
        self.assertEqual(observed[2]["exam_item"], observed[1]["exam_item"])

    def test_partial_batch_keeps_successes(self):
        question_id = self.create_question()
        params = {
            "question_id": question_id, "count": 2, "provider": "DeepSeek", "l1_policy": "English only",
            "mastery": {f"component-{i:02}": 0.0 for i in range(42)}, "roster_confirmed": True,
            "mastery_change_on_correct": 0.1, "segment_weights": {"chat": 1},
            "affect_weights": {"none": 1}, "history_weights": {"4": 1},
        }
        calls = 0

        def partial(connection, provider, model, messages, json_output=False):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise HTTPException(502, "Provider failed")
            return self.fake_provider(connection, provider, model, messages, json_output)

        with patch.object(training_workflow, "call_provider", side_effect=partial):
            result = self.client.post("/api/training/dialogues/generate", json=params).json()
        self.assertFalse(result["complete"])
        self.assertEqual([x["status"] for x in result["results"]], ["succeeded", "failed"])
        self.assertEqual(len(self.client.get("/api/training/dialogues").json()), 1)

    def test_provider_http_request_uses_configured_model(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append((self.path, self.headers["Authorization"],
                                 json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                payload = json.dumps({"choices": [{"message": {"content": "generated"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with training_db.connect() as connection:
                connection.execute(
                    "INSERT INTO config VALUES (?, ?, ?, ?, ?)",
                    ("mock", "test-token", f"http://127.0.0.1:{server.server_port}/v1", "test-model", "now"),
                )
            with training_db.connect() as connection:
                model, content = training_workflow.call_provider(
                    connection, "mock", None, [{"role": "user", "content": "sample"}], json_output=True
                )
            self.assertEqual((model, content), ("test-model", "generated"))
            self.assertEqual(requests[0][0], "/v1/chat/completions")
            self.assertEqual(requests[0][1], "Bearer test-token")
            self.assertEqual(requests[0][2]["response_format"], {"type": "json_object"})
            self.assertNotIn("test-token", json.dumps(requests[0][2]))
        finally:
            server.shutdown()
            thread.join()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
