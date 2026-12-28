"""HTTP endpoints for the training-data workflow."""

import sqlite3
from threading import Lock
from typing import Literal

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, model_validator

from services import training_db


router = APIRouter(prefix="/api/training", tags=["training"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024
OCR_LOCK = Lock()


class KnowledgeInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    type: Literal["knowledge", "strategy"]
    category: str | None = None
    name: str = Field(min_length=1)
    description: str | None = None
    mark: str | None = None
    difficulty: int | None = None


class QuestionInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    section: Literal["Listening", "Language Form and Meaning", "Reading"]
    question_type: str = Field(min_length=1)
    passage: str | None = None
    question: str = Field(min_length=1)
    option_a: str = Field(min_length=1)
    option_b: str = Field(min_length=1)
    option_c: str = Field(min_length=1)
    option_d: str = Field(min_length=1)
    correct_answer: Literal["A", "B", "C", "D"]
    knowledge_point_id: int = Field(gt=0)
    explanation: str = Field(min_length=1)
    additional_knowledge_ids: list[int] = Field(default_factory=list)
    verified: bool

    @model_validator(mode="after")
    def check_review(self):
        if not self.verified:
            raise ValueError("Confirm the answer and explanation before saving.")
        if self.knowledge_point_id in self.additional_knowledge_ids:
            raise ValueError("The primary point cannot also be an additional point.")
        if len(set(self.additional_knowledge_ids)) != len(self.additional_knowledge_ids):
            raise ValueError("Additional knowledge points must be unique.")
        return self


QUESTION_COLUMNS = (
    "section", "question_type", "passage", "question", "option_a", "option_b",
    "option_c", "option_d", "correct_answer", "knowledge_point_id", "explanation",
)


def question_detail(connection, question_id):
    row = connection.execute(
        """SELECT q.*, k.name AS exam_point FROM user_agent.questions q
           JOIN user_agent.knowledge_item k ON k.id = q.knowledge_point_id WHERE q.id = ?""",
        (question_id,),
    ).fetchone()
    if row is None:
        raise HTTPException(404, "Question not found.")
    result = dict(row)
    result["additional_knowledge_ids"] = [
        r[0] for r in connection.execute(
            "SELECT knowledge_item_id FROM user_agent.question_knowledge_items WHERE question_id = ? ORDER BY knowledge_item_id",
            (question_id,),
        )
    ]
    return result


@router.get("/knowledge")
def list_knowledge():
    with training_db.connect() as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM user_agent.knowledge_item ORDER BY name, id"
        )]


@router.post("/knowledge", status_code=201)
def create_knowledge(request: KnowledgeInput):
    with training_db.connect() as connection:
        cursor = connection.execute(
            """INSERT INTO user_agent.knowledge_item
               (type, category, name, description, mark, difficulty)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                request.type, request.category, request.name, request.description,
                request.mark, request.difficulty,
            ),
        )
        return {"id": cursor.lastrowid, **request.model_dump()}


@router.get("/questions")
def list_questions():
    with training_db.connect() as connection:
        return [dict(row) for row in connection.execute(
            """SELECT q.id, q.section, q.question_type, q.question, k.name AS exam_point
               FROM user_agent.questions q JOIN user_agent.knowledge_item k ON k.id = q.knowledge_point_id
               ORDER BY q.id DESC"""
        )]


@router.get("/questions/{question_id}")
def get_question(question_id: int):
    with training_db.connect() as connection:
        return question_detail(connection, question_id)


def write_question(connection, request, question_id=None):
    values = tuple(getattr(request, name) for name in QUESTION_COLUMNS)
    if question_id is None:
        columns = ", ".join(QUESTION_COLUMNS)
        placeholders = ", ".join("?" for _ in QUESTION_COLUMNS)
        cursor = connection.execute(
            f"INSERT INTO user_agent.questions ({columns}) VALUES ({placeholders})", values
        )
        question_id = cursor.lastrowid
    else:
        question_detail(connection, question_id)
        connection.execute(
            "DELETE FROM user_agent.question_knowledge_items WHERE question_id = ?", (question_id,)
        )
        assignments = ", ".join(f"{name} = ?" for name in QUESTION_COLUMNS)
        connection.execute(
            f"UPDATE user_agent.questions SET {assignments} WHERE id = ?", (*values, question_id)
        )
    connection.executemany(
        "INSERT INTO user_agent.question_knowledge_items (question_id, knowledge_item_id) VALUES (?, ?)",
        [(question_id, item_id) for item_id in request.additional_knowledge_ids],
    )
    return question_detail(connection, question_id)


@router.post("/questions", status_code=201)
def create_question(request: QuestionInput):
    try:
        with training_db.connect() as connection:
            return write_question(connection, request)
    except sqlite3.IntegrityError as error:
        raise HTTPException(400, f"Question could not be saved: {error}") from error


@router.put("/questions/{question_id}")
def update_question(question_id: int, request: QuestionInput):
    try:
        with training_db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute(
                "SELECT 1 FROM synthesis_prompt WHERE question_id = ? LIMIT 1", (question_id,)
            ).fetchone():
                raise HTTPException(409, "Question is referenced by a dialogue and cannot be changed.")
            return write_question(connection, request, question_id)
    except sqlite3.IntegrityError as error:
        raise HTTPException(400, f"Question could not be saved: {error}") from error


@router.delete("/questions/{question_id}")
def delete_question(question_id: int):
    try:
        with training_db.connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            question_detail(connection, question_id)
            if connection.execute(
                "SELECT 1 FROM synthesis_prompt WHERE question_id = ? LIMIT 1", (question_id,)
            ).fetchone():
                raise HTTPException(409, "Question is referenced by a dialogue.")
            connection.execute("DELETE FROM user_agent.questions WHERE id = ?", (question_id,))
        return {"deleted": True}
    except sqlite3.IntegrityError as error:
        raise HTTPException(409, "Question is referenced by another record.") from error


@router.post("/ocr")
def recognize_question(request: Request, image: UploadFile = File(...)):
    if image.content_type not in {"image/jpeg", "image/png", "image/webp", "image/bmp"}:
        raise HTTPException(400, "Upload a JPEG, PNG, WebP, or BMP image.")
    image_data = image.file.read(MAX_IMAGE_BYTES + 1)
    if not image_data or len(image_data) > MAX_IMAGE_BYTES:
        raise HTTPException(400, "Image must be nonempty and no larger than 10 MB.")
    if not OCR_LOCK.acquire(blocking=False):
        raise HTTPException(429, "Another OCR request is running. Please wait for it to finish.")
    try:
        runtime = getattr(request.app.state, "ocr_runtime", None)
        if runtime is None:
            raise HTTPException(503, "The local vision model is unavailable.")
        return runtime.recognize_question(image_data)
    finally:
        OCR_LOCK.release()
