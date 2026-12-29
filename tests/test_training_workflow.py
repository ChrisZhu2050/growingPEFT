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

from services import ocr_worker, training_db, training_workflow
from services.training_api import router as question_router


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

    def create_question(self):
        knowledge = self.client.post("/api/training/knowledge", json={"name": "simple past", "type": "knowledge"})
        self.assertEqual(knowledge.status_code, 201, knowledge.text)
        question = {
            "section": "Language Form and Meaning", "question_type": "grammar", "passage": "",
            "question": "She ___ to the park yesterday.", "option_a": "go", "option_b": "went",
            "option_c": "gone", "option_d": "going", "correct_answer": "B",
            "knowledge_point_id": knowledge.json()["id"], "explanation": "Yesterday requires the simple past.",
            "verified": True,
        }
        response = self.client.post("/api/training/questions", json=question)
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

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
