"""Generate dialogue and training records from verified question data."""

import json
import math
import random
import re
import sqlite3
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from services import training_db
from services.training_api import question_detail


router = APIRouter(prefix="/api/training", tags=["training"])

MOVES = [
    "Verification", "Correct Response", "Topic Contingent", "Response-Contingent",
    "Bugs", "Error Flagging", "Hint", "Guided revision / Cue", "Try Again",
    "Clarification Check", "Prompt", "Backchannel", "Affective / Social Feedback",
    "Exam Point Explanation", "Option Elimination", "Strategy Tip", "L1 Support",
]

SHARED_SYSTEM = """You are a personal study companion for a 9–12 year old primary school pupil preparing for TOEFL Junior. Be a playful, supportive companion, never a lecturer or servile butler.
Write only your next message: 2–4 short plain-text sentences with 1–2 emojis, one concrete point and a small example. Offer choices, not orders.
Guide the learner by default without revealing the answer. Give the correct answer and one short explanation when asked directly, when the learner does not know, or after a second wrong answer following your hint.
Ground judgments in the exam item. Acknowledge feelings warmly and make difficult steps smaller. Praise specific effort, not grades or intelligence.
Follow the stated L1 policy: primarily Chinese with English exam text for Chinese scaffolding, or simple English only. Use the supplied learner name or none; never invent one.
Never reveal hidden information, mastery values, sampling metadata, labels, or an answer key. Do not write the learner's next turn."""

SYNTHESIS_SYSTEM = """Generate one TOEFL Junior dialogue segment as valid JSON only, with keys exam_item, dialogue_history, move_labels, reason, affective_context, suggested_moves, evidence_note.
dialogue_history is an array of exactly the requested number of alternating assistant/master turns, starting with assistant and ending with master. Every assistant turn is 2–4 short sentences with 1–2 emojis.
Use the supplied L1 policy and learner name. Do not invent a name; when English only has no name, do not address the learner. The learner is 9–12; the assistant is a friendly, playful study companion.
Do not write the next assistant turn. The assistant must never reveal the correct answer in the dialogue history; a learner may answer correctly.
An opening greets without teaching; knowledge starts from the lowest mastery component, asking permission before explaining when mastery is below 0.1; chat is small talk without exam content.
An item presents the supplied question unchanged and prompts an attempt. A post_item acknowledges the just-completed attempt and offers a choice, without repeating its question or answer.
For opening, knowledge and chat, no exam item information may appear. Echo the supplied exam_item unchanged in the output.
For item reason A the learner asks for the answer; B ends with a second wrong answer after a hint; C says they do not know; D has no wrong answer; E ends with a first wrong answer without a hint; F ends with a learner-corrected wrong answer.
Infer 1–3 suggested_moves from the last master turn. Use only these exact names: """ + ", ".join(MOVES) + """.
Correct Response is mandatory only when gold_answer_required is true; it and Option Elimination are forbidden for non-item segments. Add Affective / Social Feedback when the affect is not none.
move_labels describes the last master turn using move_type Q/A/S/F/O, move_status A/P/N and context_tag Listening/Language Form and Meaning/Reading/n/a. Non-answer turns must use N.
Start evidence_note with jump_intent=continue, jump_intent=knowledge, jump_intent=item, jump_intent=chat, or jump_intent=post_item, followed by a semicolon and evidence.
Keep metadata out of the dialogue. Follow the requested segment type, reason, history length and code mixing."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "Provider redirected request", headers, fp)


def call_provider(connection, provider, model, messages, json_output=False):
    row = connection.execute(
        "SELECT base_url, license_key, model FROM config WHERE provider = ?", (provider,)
    ).fetchone()
    if not row:
        raise HTTPException(400, "The selected provider is not configured.")
    model = (model or row["model"] or "").strip()
    if not model:
        raise HTTPException(400, "The provider model must be configured.")
    url = row["base_url"].rstrip("/") + "/chat/completions"
    parts = urlsplit(url)
    if parts.scheme != "https" and not (
        parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost", "::1")
    ):
        raise HTTPException(400, "Provider base URL must use HTTPS, except for localhost.")
    body = {"model": model, "messages": messages}
    if json_output:
        body["response_format"] = {"type": "json_object"}
    request = Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + row["license_key"]},
        method="POST",
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=120) as response:
            data = json.loads(response.read())
        content = data["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty response")
        return model, content.strip()
    except HTTPError as error:
        raise HTTPException(502, f"Provider request failed (HTTP {error.code}).") from error
    except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as error:
        raise HTTPException(502, "Provider request failed or returned an invalid response.") from error


def draw(weights, valid):
    choices = [(key, weights.get(key, 0)) for key in valid if weights.get(key, 0) > 0]
    if not choices:
        raise HTTPException(400, "No positive sampling weight for an eligible choice.")
    return random.choices([key for key, _ in choices], weights=[value for _, value in choices])[0]


class SynthesisInput(BaseModel):
    question_id: int = Field(gt=0)
    count: int = Field(default=1, ge=1, le=50)
    provider: str
    model: str | None = None
    l1_policy: str
    learner_name: str | None = None
    mastery: dict[str, float]
    roster_confirmed: bool
    learner_errors: list[str] = Field(default_factory=list)
    mastery_change_on_correct: float = Field(ge=-1, le=1)
    scenario: str | None = None
    segment_weights: dict[str, float] = Field(
        default_factory=lambda: {"opening": 1, "knowledge": 1, "item": 1, "post_item": 1, "chat": 1}
    )
    reason_weights: dict[str, float] = Field(
        default_factory=lambda: {name: 1 for name in "ABCDEF"}
    )
    affect_weights: dict[str, float] = Field(
        default_factory=lambda: {"none": 0.7, "shares_feeling": 0.15, "anxious": 0.15}
    )
    code_mixing_weights: dict[str, float] = Field(
        default_factory=lambda: {"EN": 1, "MIXED": 1, "ZH": 1}
    )
    history_weights: dict[str, float] = Field(
        default_factory=lambda: {"4": 1, "8": 1, "10": 1, "12": 1}
    )

    @model_validator(mode="after")
    def validate_settings(self):
        if self.l1_policy not in ("Chinese scaffolding allowed", "English only"):
            raise ValueError("Invalid L1 policy.")
        if not self.roster_confirmed or len(self.mastery) not in (42, 45):
            raise ValueError("Confirm the full roster as 42 components or 42 components plus three question types.")
        if any(not key.strip() or value != 0 for key, value in self.mastery.items()):
            raise ValueError("Each component must have a name and start at 0.0.")
        for weights, allowed in (
            (self.segment_weights, {"opening", "knowledge", "item", "post_item", "chat"}),
            (self.reason_weights, set("ABCDEF")),
            (self.affect_weights, {"none", "shares_feeling", "anxious"}),
            (self.code_mixing_weights, {"EN", "MIXED", "ZH"}),
            (self.history_weights, {"4", "8", "10", "12"}),
        ):
            if (set(weights) - allowed or any(not math.isfinite(value) or value < 0 for value in weights.values())
                    or not any(weights.values())):
                raise ValueError("Sampling weights must be non-negative with a positive total.")
        return self


def validate_dialogue(data, inputs):
    if not isinstance(data, dict):
        raise ValueError("Response is not a JSON object.")
    required = {"exam_item", "dialogue_history", "move_labels", "reason",
                "affective_context", "suggested_moves", "evidence_note"}
    if set(data) != required:
        raise ValueError("Response is missing required fields or contains unexpected fields.")
    if data["exam_item"] != inputs["exam_item"]:
        raise ValueError("The returned exam item does not match the input.")
    if data["reason"] != inputs["reason"] or data["affective_context"] != inputs["affective_context"]:
        raise ValueError("Returned sampling labels do not match the input.")
    dialogue = data["dialogue_history"]
    if not isinstance(dialogue, list) or len(dialogue) != inputs["history_length"]:
        raise ValueError("Dialogue length does not match the requested length.")
    for index, turn in enumerate(dialogue):
        if (not isinstance(turn, dict) or set(turn) != {"role", "text"}
                or turn["role"] != ("assistant" if index % 2 == 0 else "master")
                or not isinstance(turn["text"], str) or not turn["text"].strip()):
            raise ValueError("Dialogue roles, order or text are invalid.")
    labels = data["move_labels"]
    if (not isinstance(labels, dict) or set(labels) != {"move_type", "move_status", "context_tag"}
            or labels["move_type"] not in ("Q", "A", "S", "F", "O") or labels["move_status"] not in ("A", "P", "N")
            or (labels["move_type"] != "A" and labels["move_status"] != "N")
            or labels["context_tag"] not in ("Listening", "Language Form and Meaning", "Reading", "n/a")):
        raise ValueError("Invalid last-turn labels.")
    moves = data["suggested_moves"]
    if (not isinstance(moves, list) or not 1 <= len(moves) <= 3
            or any(move not in MOVES for move in moves) or len(set(moves)) != len(moves)):
        raise ValueError("Invalid suggested moves.")
    if ("Correct Response" in moves) != inputs["gold_answer_required"]:
        raise ValueError("Suggested moves do not match the answer requirement.")
    if inputs["segment_type"] != "item" and "Option Elimination" in moves:
        raise ValueError("Option elimination is not allowed in non-item segments.")
    if inputs["segment_type"] == "chat" and any(
        move not in {"Topic Contingent", "Prompt", "Backchannel", "Affective / Social Feedback"} for move in moves
    ):
        raise ValueError("Invalid chat move.")
    if inputs["affective_context"] != "none" and "Affective / Social Feedback" not in moves:
        raise ValueError("Emotional contexts require supportive feedback.")
    if not isinstance(data["evidence_note"], str) or not data["evidence_note"].strip():
        raise ValueError("Missing evidence note.")
    if not re.match(r"^jump_intent=(continue|knowledge|item|chat|post_item);", data["evidence_note"]):
        raise ValueError("Evidence note must begin with a valid jump_intent.")
    return dialogue


def exam_item(question):
    return {
        "section": question["section"],
        "question_type": question["question_type"],
        "passage": question["passage"],
        "question": question["question"],
        "options": [question[f"option_{letter}"] for letter in "abcd"],
        "correct_answer": question["correct_answer"],
        "exam_point": question["exam_point"],
        "explanation": question["explanation"],
    }


def require_listening_transcript(question):
    if (question["section"] == "Listening" and question["has_audio"]
            and not (question["passage"] or "").strip()):
        raise HTTPException(400, "Add and review a listening transcript before generating training data.")


def require_verified_question(question):
    if not question["verified"]:
        raise HTTPException(400, "Review the question, answer and explanation before generating training data.")


def parse_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError("Provider did not return valid JSON.") from error


@router.get("/dialogues")
def list_dialogues():
    with training_db.connect() as connection:
        rows = connection.execute(
            """SELECT s.*, q.question, r.id AS reference_id
               FROM synthesis_prompt s LEFT JOIN user_agent.questions q ON q.id = s.question_id
               LEFT JOIN reference_response r ON r.synthesis_prompt_id = s.id ORDER BY s.id DESC"""
        )
        return [dict(row) for row in rows]


@router.post("/dialogues/generate")
def generate_dialogues(request: SynthesisInput):
    results = []
    with training_db.connect() as connection:
        question = question_detail(connection, request.question_id)
        require_verified_question(question)
        require_listening_transcript(question)
        can_select_item = request.count > 1 and request.segment_weights.get("item", 0) > 0
        if request.count > 1 and not any(
            request.segment_weights.get(segment, 0) > 0 for segment in ("opening", "knowledge", "item", "chat")
        ):
            raise HTTPException(400, "The second segment needs a positive weight for an initially eligible segment.")
        mix_options = ["EN"] if request.l1_policy == "English only" else ["ZH", "MIXED"]
        if not any(request.code_mixing_weights.get(option, 0) > 0 for option in mix_options):
            raise HTTPException(400, "Code-mixing weights must allow the selected L1 policy.")
        if (can_select_item and any(request.reason_weights.get(reason, 0) > 0 for reason in ("B", "F"))
                and not any(request.history_weights.get(length, 0) > 0 for length in ("8", "10", "12"))):
            raise HTTPException(400, "Reasons B and F require a positive long-history weight.")
        if can_select_item and not any(e.strip() for e in request.learner_errors):
            raise HTTPException(400, "Provide at least one learner error matching the selected exam point.")
        if (can_select_item
                and any(request.reason_weights.get(reason, 0) > 0 for reason in ("D", "F"))
                and question["exam_point"] not in request.mastery):
            raise HTTPException(400, "The selected primary exam point must appear in the mastery roster.")
        mastery = dict(request.mastery)
        last_completed = False
        session_context = None
        for index in range(request.count):
            try:
                available = ["opening", "knowledge", "item", "chat"]
                if last_completed:
                    available.append("post_item")
                segment = "opening" if index == 0 else draw(request.segment_weights, available)
                reason = draw(request.reason_weights, list("ABCDEF")) if segment == "item" else "n/a"
                affect = draw(request.affect_weights, ["none", "shares_feeling", "anxious"])
                lengths = ["8", "10", "12"] if reason in ("B", "F") else ["4", "8", "10", "12"]
                length = int(draw(request.history_weights, lengths))
                mixing = draw(request.code_mixing_weights, mix_options)
                component = min(mastery, key=lambda key: (mastery[key], key))
                is_item = segment in ("item", "post_item")
                inputs = {
                    "segment_type": segment, "exam_item": exam_item(question) if is_item else None,
                    "scenario": request.scenario if is_item else None,
                    "item_position": ("consolidation" if request.scenario and index > 0 else "first") if segment == "item" else None,
                    "session_context": session_context, "warm_up_component": component,
                    "l1_policy": request.l1_policy, "learner_name": request.learner_name,
                    "knowledge_component_mastery": mastery.copy(),
                    "gold_answer_required": segment == "item" and reason in ("A", "B", "C"),
                    "reason": reason, "affective_context": affect,
                    "required_learner_error": random.choice([e.strip() for e in request.learner_errors if e.strip()]) if segment == "item" else "n/a",
                    "code_mixing_pattern": mixing, "history_length": length,
                }
                messages = [
                    {"role": "system", "content": SYNTHESIS_SYSTEM},
                    {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
                ]
                _, content = call_provider(connection, request.provider, request.model, messages, json_output=True)
                response = parse_json(content)
                dialogue = validate_dialogue(response, inputs)
                connection.execute("BEGIN IMMEDIATE")
                if question_detail(connection, request.question_id) != question:
                    raise HTTPException(409, "The question changed during generation; retry with the reviewed question.")
                cursor = connection.execute(
                    """INSERT INTO synthesis_prompt
                       (segment_type, reason, affective_context, code_mixing_pattern, history_length,
                        required_learner_error, question_id, scenario, item_position, l1_policy, learner_name,
                        gold_answer_required, warm_up_component, knowledge_component_mastery, session_context,
                        prompt, dialogue) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (segment, reason, affect, mixing, length, inputs["required_learner_error"], request.question_id,
                     request.scenario, inputs["item_position"], request.l1_policy, request.learner_name,
                     int(inputs["gold_answer_required"]), component, json.dumps(mastery, ensure_ascii=False),
                     session_context, json.dumps(messages, ensure_ascii=False), json.dumps(dialogue, ensure_ascii=False)),
                )
                results.append({"id": cursor.lastrowid, "status": "succeeded"})
                connection.commit()
                last_completed = (segment == "item" and reason in ("D", "F")
                                  and response["move_labels"]["move_type"] == "A"
                                  and response["move_labels"]["move_status"] == "A")
                jump = re.match(r"^jump_intent=(continue|knowledge|item|chat|post_item);", response["evidence_note"]).group(1)
                session_context = f"Previous segment: {segment}; jump intent: {jump}."
                if last_completed:
                    point = question["exam_point"]
                    previous = mastery[point]
                    mastery[point] = max(0.0, min(1.0, previous + request.mastery_change_on_correct))
                    session_context += f" Mastery change: {point} {mastery[point] - previous:+.3f}."
            except (HTTPException, ValueError, sqlite3.IntegrityError) as error:
                message = error.detail if isinstance(error, HTTPException) else str(error)
                results.append({"index": index + 1, "status": "failed", "error": message})
                break
    return {"requested": request.count, "results": results, "complete": len(results) == request.count and all(
        result["status"] == "succeeded" for result in results
    )}


@router.delete("/dialogues/{record_id}")
def delete_dialogue(record_id: int):
    try:
        with training_db.connect() as connection:
            cursor = connection.execute("DELETE FROM synthesis_prompt WHERE id = ?", (record_id,))
            if not cursor.rowcount:
                raise HTTPException(404, "Dialogue not found.")
        return {"deleted": True}
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Dialogue is referenced by a reference response.") from error


class ReferenceInput(BaseModel):
    dialogue_ids: list[int] = Field(min_length=1, max_length=50)
    provider: str
    model: str | None = None


def get_dialogue(connection, record_id):
    row = connection.execute("SELECT * FROM synthesis_prompt WHERE id = ?", (record_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Dialogue not found.")
    data = dict(row)
    try:
        turns = json.loads(data["dialogue"])
        if (not isinstance(turns, list) or len(turns) != data["history_length"]
                or any(not isinstance(turn, dict) or set(turn) != {"role", "text"}
                       or turn["role"] != ("assistant" if i % 2 == 0 else "master")
                       or not isinstance(turn["text"], str) or not turn["text"].strip()
                       for i, turn in enumerate(turns))):
            raise ValueError("Invalid dialogue.")
    except (TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(400, "Source dialogue is missing or invalid.") from error
    return data, turns


@router.get("/references")
def list_references():
    with training_db.connect() as connection:
        return [dict(row) for row in connection.execute(
            """SELECT r.*, b.sample_id FROM reference_response r
               LEFT JOIN base_entry b ON b.reference_response_id = r.id ORDER BY r.id DESC"""
        )]


@router.post("/references/generate")
def generate_references(request: ReferenceInput):
    results = []
    with training_db.connect() as connection:
        for record_id in request.dialogue_ids:
            try:
                data, _ = get_dialogue(connection, record_id)
                messages = [
                    {"role": "system", "content": SHARED_SYSTEM + "\nWrite the next assistant turn after the final master turn. The source metadata is private."},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                ]
                model, content = call_provider(connection, request.provider, request.model, messages)
                cursor = connection.execute(
                    """INSERT INTO reference_response (synthesis_prompt_id, model, prompt, response)
                       VALUES (?, ?, ?, ?) ON CONFLICT(synthesis_prompt_id) DO UPDATE SET
                       model=excluded.model, prompt=excluded.prompt, response=excluded.response
                       RETURNING id""",
                    (record_id, model, json.dumps(messages, ensure_ascii=False), content),
                )
                results.append({"source_id": record_id, "id": cursor.fetchone()[0], "status": "succeeded"})
                connection.commit()
            except (HTTPException, sqlite3.IntegrityError) as error:
                results.append({"source_id": record_id, "status": "failed",
                                "error": error.detail if isinstance(error, HTTPException) else str(error)})
    return {"results": results, "complete": all(result["status"] == "succeeded" for result in results)}


@router.delete("/references/{record_id}")
def delete_reference(record_id: int):
    try:
        with training_db.connect() as connection:
            if not connection.execute("DELETE FROM reference_response WHERE id = ?", (record_id,)).rowcount:
                raise HTTPException(404, "Reference response not found.")
        return {"deleted": True}
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Reference response is referenced by a base entry.") from error


class MoveLabels(BaseModel):
    move_type: str
    move_status: str
    context_tag: str

    @model_validator(mode="after")
    def valid_labels(self):
        if (self.move_type not in ("Q", "A", "S", "F", "O")
                or self.move_status not in ("A", "P", "N")
                or (self.move_type != "A" and self.move_status != "N")
                or self.context_tag not in ("Listening", "Language Form and Meaning", "Reading", "n/a")):
            raise ValueError("Invalid move labels.")
        return self


class BaseInput(BaseModel):
    reference_response_id: int = Field(gt=0)
    sample_id: str = Field(min_length=1)
    exam_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    score_band: str = Field(min_length=1)
    age_band: int = Field(ge=9, le=12)
    correct_rationale: str = Field(min_length=1)
    distractor_rationale: str = Field(min_length=1)
    gold_moves: list[str] = Field(min_length=1, max_length=3)
    last_student_move: MoveLabels
    teacher_taxonomy_labels: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_text(self):
        for value in (self.sample_id, self.exam_id, self.split, self.score_band,
                      self.correct_rationale, self.distractor_rationale):
            if not value.strip():
                raise ValueError("Required text must not be blank.")
        if any(move not in MOVES for move in self.gold_moves):
            raise ValueError("Gold moves must use the exact synthesis codebook labels.")
        if any(not label.strip() for label in self.teacher_taxonomy_labels):
            raise ValueError("Teacher taxonomy labels cannot be blank.")
        return self


def make_base(connection, request):
    ref = connection.execute("SELECT * FROM reference_response WHERE id = ?", (request.reference_response_id,)).fetchone()
    if not ref or not ref["response"].strip():
        raise HTTPException(404, "Reference response not found or empty.")
    synthesis, turns = get_dialogue(connection, ref["synthesis_prompt_id"])
    question = question_detail(connection, synthesis["question_id"])
    require_verified_question(question)
    require_listening_transcript(question)
    if ("Correct Response" in request.gold_moves) != bool(synthesis["gold_answer_required"]):
        raise HTTPException(400, "Gold moves conflict with the answer requirement.")
    item = exam_item(question)
    del item["explanation"]
    item["correct_rationale"] = request.correct_rationale
    item["distractor_rationale"] = request.distractor_rationale
    try:
        mastery = json.loads(synthesis["knowledge_component_mastery"])
        if (not isinstance(mastery, dict) or not mastery
                or any(not isinstance(value, (int, float)) or not 0 <= value <= 1 for value in mastery.values())):
            raise ValueError
    except (ValueError, TypeError) as error:
        raise HTTPException(400, "Source mastery vector is invalid.") from error
    history = [{"role": "teacher" if turn["role"] == "assistant" else "student", "text": turn["text"]}
               for turn in turns]
    return {
        "sample_id": request.sample_id.strip(), "exam_id": request.exam_id.strip(), "split": request.split.strip(),
        "exam_item": item,
        "student_profile": {"score_band": request.score_band, "age_band": request.age_band,
                            "l1_policy": synthesis["l1_policy"], "knowledge_component_mastery": mastery},
        "dialogue_history": history,
        "meta": {"reason": synthesis["reason"], "gold_answer_required": bool(synthesis["gold_answer_required"]),
                 "gold_moves": request.gold_moves, "code_mixing": synthesis["code_mixing_pattern"],
                 "history_length_band": "short" if len(turns) == 4 else "long",
                 "last_student_move": request.last_student_move.model_dump(),
                 "reference_teacher_response": ref["response"],
                 "teacher_taxonomy_labels": request.teacher_taxonomy_labels},
    }


@router.post("/base-entries/preview")
def preview_base(request: BaseInput):
    with training_db.connect() as connection:
        return make_base(connection, request)


@router.post("/base-entries", status_code=201)
def create_base(request: BaseInput):
    try:
        with training_db.connect() as connection:
            entry = make_base(connection, request)
            connection.execute(
                """INSERT INTO base_entry
                   (sample_id, reference_response_id, exam_id, split, exam_item, student_profile, dialogue_history, meta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (entry["sample_id"], request.reference_response_id, entry["exam_id"], entry["split"],
                 *(json.dumps(entry[key], ensure_ascii=False) for key in
                   ("exam_item", "student_profile", "dialogue_history", "meta"))),
            )
            return entry
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Sample ID or reference response is already used.") from error


@router.get("/base-entries")
def list_base_entries():
    with training_db.connect() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM base_entry ORDER BY sample_id")]


@router.delete("/base-entries/{sample_id}")
def delete_base(sample_id: str):
    try:
        with training_db.connect() as connection:
            if not connection.execute("DELETE FROM base_entry WHERE sample_id = ?", (sample_id,)).rowcount:
                raise HTTPException(404, "Base entry not found.")
        return {"deleted": True}
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Base entry is referenced by training records.") from error


class TrainingBatch(BaseModel):
    sample_ids: list[str] = Field(min_length=1, max_length=500)


def training_payload(connection, sample_id, kind):
    row = connection.execute(
        """SELECT b.*, s.segment_type, s.affective_context, s.learner_name,
                  s.warm_up_component, s.history_length, s.reason AS source_reason
           FROM base_entry b JOIN reference_response r ON r.id = b.reference_response_id
           JOIN synthesis_prompt s ON s.id = r.synthesis_prompt_id WHERE b.sample_id = ?""",
        (sample_id,),
    ).fetchone()
    if not row:
        raise HTTPException(404, "Base entry or source not found.")
    try:
        item, profile, history, meta = (json.loads(row[key]) for key in
                                         ("exam_item", "student_profile", "dialogue_history", "meta"))
        options = item["options"]
        answer = item["correct_answer"]
        if (not isinstance(options, list) or len(options) != 4 or answer not in ("A", "B", "C", "D")
                or any(not isinstance(option, str) or not option.strip() for option in options)):
            raise ValueError("Invalid question options or answer.")
        if not isinstance(history, list) or len(history) != row["history_length"]:
            raise ValueError("Invalid dialogue length.")
        lines = []
        for index, turn in enumerate(history):
            expected = "teacher" if index % 2 == 0 else "student"
            if turn["role"] != expected or not isinstance(turn["text"], str) or not turn["text"].strip():
                raise ValueError("Invalid dialogue turn.")
            role = "assistant" if expected == "teacher" else "master"
            lines.append(f"{role}: {turn['text']}")
        if meta["reason"] != row["source_reason"]:
            raise ValueError("Source reason does not match base entry.")
        gold_moves = meta["gold_moves"]
        if not isinstance(gold_moves, list) or not gold_moves or any(move not in MOVES for move in gold_moves):
            raise ValueError("Unmappable gold move.")
        user = (f"Exam item:\n- Section: {item['section']}\n- Passage: {item['passage'] or ''}"
                f"\n- Question: {item['question']}\n- Options: "
                + "  ".join(f"{letter}. {option}" for letter, option in zip("ABCD", options))
                + f"\n\nLearner profile:\n- L1 policy: {profile['l1_policy']}"
                + (f"\n- Learner's English name: {row['learner_name']}" if row["learner_name"] else "")
                + "\n\nDialogue history (assistant = study companion, master = learner):\n" + "\n".join(lines))
        messages = [{"role": "system", "content": SHARED_SYSTEM}, {"role": "user", "content": user}]
        if kind == "lora":
            response = meta["reference_teacher_response"]
            if not isinstance(response, str) or not response.strip():
                raise ValueError("Missing reference teacher response.")
            return {"messages": messages + [{"role": "assistant", "content": response}]}
        hidden_item = dict(item)
        hidden_item["correct_answer_text"] = options[ord(answer) - ord("A")]
        hidden_profile = dict(profile)
        hidden_profile.update(learner_name=row["learner_name"], warm_up_component=row["warm_up_component"])
        hidden = {
            "sample_id": sample_id, "exam_id": row["exam_id"], "segment_type": row["segment_type"],
            "reason": meta["reason"], "gold_answer_required": meta["gold_answer_required"],
            "gold_moves": [f"{MOVES.index(move) + 1} {move}" for move in gold_moves],
            "code_mixing": meta["code_mixing"], "affective_context": row["affective_context"],
            "history_length_band": f"{meta['history_length_band']}: {len(history)}",
            "move_labels": meta["last_student_move"], "exam_item": hidden_item, "student_profile": hidden_profile,
        }
        return {"prompt": messages, "hidden": hidden}
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise HTTPException(400, f"Invalid base entry or source data: {error}") from error


@router.get("/{kind}/preview/{sample_id}")
def preview_training(kind: str, sample_id: str):
    if kind not in ("lora", "grpo"):
        raise HTTPException(404, "Unknown training format.")
    with training_db.connect() as connection:
        return training_payload(connection, sample_id, kind)


@router.post("/{kind}/generate")
def generate_training(kind: str, request: TrainingBatch):
    if kind not in ("lora", "grpo"):
        raise HTTPException(404, "Unknown training format.")
    results = []
    with training_db.connect() as connection:
        for sample_id in request.sample_ids:
            try:
                payload = training_payload(connection, sample_id, kind)
                if kind == "lora":
                    cursor = connection.execute(
                        "INSERT INTO lora_training_data (sample_id, messages) VALUES (?, ?)",
                        (sample_id, json.dumps(payload["messages"], ensure_ascii=False)),
                    )
                else:
                    cursor = connection.execute(
                        "INSERT INTO grpo_training_data (sample_id, prompt, hidden) VALUES (?, ?, ?)",
                        (sample_id, json.dumps(payload["prompt"], ensure_ascii=False),
                         json.dumps(payload["hidden"], ensure_ascii=False)),
                    )
                results.append({"sample_id": sample_id, "id": cursor.lastrowid, "status": "succeeded"})
            except (HTTPException, sqlite3.IntegrityError) as error:
                results.append({"sample_id": sample_id, "status": "failed",
                                "error": error.detail if isinstance(error, HTTPException) else str(error)})
    return {"results": results, "complete": all(result["status"] == "succeeded" for result in results)}


@router.get("/{kind}/records")
def list_training(kind: str):
    if kind not in ("lora", "grpo"):
        raise HTTPException(404, "Unknown training format.")
    table = "lora_training_data" if kind == "lora" else "grpo_training_data"
    with training_db.connect() as connection:
        return [dict(row) for row in connection.execute(
            f"SELECT t.*, b.split FROM {table} t JOIN base_entry b ON b.sample_id = t.sample_id ORDER BY t.id DESC"
        )]


@router.delete("/{kind}/records/{record_id}")
def delete_training(kind: str, record_id: int):
    if kind not in ("lora", "grpo"):
        raise HTTPException(404, "Unknown training format.")
    table = "lora_training_data" if kind == "lora" else "grpo_training_data"
    with training_db.connect() as connection:
        if not connection.execute(f"DELETE FROM {table} WHERE id = ?", (record_id,)).rowcount:
            raise HTTPException(404, "Training record not found.")
    return {"deleted": True}
