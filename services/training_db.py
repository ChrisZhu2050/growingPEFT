"""SQLite storage for the training-data workflow."""

from contextlib import closing, contextmanager
from pathlib import Path

from services import database_key
from services.sqlcipher_bridge import Connection


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRAIN_DB = DATA_DIR / "Train_Data.db"
USER_DB = DATA_DIR / "User_Agent.db"

USER_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY CHECK(length(id) = 16),
    english_name TEXT NOT NULL,
    teaching_language TEXT NOT NULL CHECK(teaching_language IN ('zh', 'en')),
    age INTEGER CHECK(age >= 0)
);
CREATE TABLE IF NOT EXISTS knowledge_item (
    id INTEGER PRIMARY KEY,
    type TEXT NOT NULL CHECK(type IN ('knowledge', 'strategy')),
    category TEXT,
    name TEXT NOT NULL,
    description TEXT,
    mark TEXT,
    difficulty INTEGER
);
CREATE TABLE IF NOT EXISTS user_knowledge_mastery (
    user_id TEXT NOT NULL REFERENCES users(id),
    knowledge_item_id INTEGER NOT NULL REFERENCES knowledge_item(id),
    mastery REAL NOT NULL CHECK(mastery BETWEEN 0 AND 1),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (user_id, knowledge_item_id)
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    section TEXT NOT NULL CHECK(section IN ('Listening', 'Language Form and Meaning', 'Reading')),
    question_type TEXT NOT NULL,
    passage TEXT,
    question TEXT NOT NULL,
    option_a TEXT NOT NULL,
    option_b TEXT NOT NULL,
    option_c TEXT NOT NULL,
    option_d TEXT NOT NULL,
    correct_answer TEXT NOT NULL CHECK(correct_answer IN ('A', 'B', 'C', 'D')),
    knowledge_point_id INTEGER NOT NULL REFERENCES knowledge_item(id),
    explanation TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS question_knowledge_items (
    question_id INTEGER NOT NULL REFERENCES questions(id) ON DELETE CASCADE,
    knowledge_item_id INTEGER NOT NULL REFERENCES knowledge_item(id),
    PRIMARY KEY (question_id, knowledge_item_id)
);
CREATE TRIGGER IF NOT EXISTS question_extra_not_primary_insert
BEFORE INSERT ON question_knowledge_items
WHEN NEW.knowledge_item_id = (SELECT knowledge_point_id FROM questions WHERE id = NEW.question_id)
BEGIN SELECT RAISE(ABORT, 'Additional knowledge point is already the primary point'); END;
CREATE TRIGGER IF NOT EXISTS question_extra_not_primary_update
BEFORE UPDATE ON question_knowledge_items
WHEN NEW.knowledge_item_id = (SELECT knowledge_point_id FROM questions WHERE id = NEW.question_id)
BEGIN SELECT RAISE(ABORT, 'Additional knowledge point is already the primary point'); END;
CREATE TRIGGER IF NOT EXISTS question_primary_not_extra_update
BEFORE UPDATE OF knowledge_point_id ON questions
WHEN EXISTS (SELECT 1 FROM question_knowledge_items
             WHERE question_id = NEW.id AND knowledge_item_id = NEW.knowledge_point_id)
BEGIN SELECT RAISE(ABORT, 'Primary knowledge point is already an additional point'); END;
CREATE TABLE IF NOT EXISTS user_question_results (
    user_id TEXT NOT NULL REFERENCES users(id),
    question_id INTEGER NOT NULL REFERENCES questions(id),
    score REAL NOT NULL,
    max_score REAL NOT NULL CHECK(max_score > 0),
    completed_at TEXT NOT NULL,
    CHECK(score >= 0 AND score <= max_score),
    PRIMARY KEY (user_id, question_id)
);
"""

TRAIN_SCHEMA = """
CREATE TABLE IF NOT EXISTS config (
    provider TEXT PRIMARY KEY,
    license_key TEXT NOT NULL,
    base_url TEXT NOT NULL,
    model TEXT,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS synthesis_prompt (
    id INTEGER PRIMARY KEY,
    segment_type TEXT NOT NULL CHECK(segment_type IN ('opening', 'knowledge', 'item', 'post_item', 'chat')),
    reason TEXT NOT NULL CHECK(reason IN ('A', 'B', 'C', 'D', 'E', 'F', 'n/a')),
    affective_context TEXT NOT NULL CHECK(affective_context IN ('none', 'shares_feeling', 'anxious')),
    code_mixing_pattern TEXT NOT NULL CHECK(code_mixing_pattern IN ('EN', 'MIXED', 'ZH')),
    history_length INTEGER NOT NULL CHECK(history_length IN (4, 8, 10, 12)),
    required_learner_error TEXT NOT NULL,
    question_id INTEGER NOT NULL,
    scenario TEXT,
    item_position TEXT CHECK(item_position IN ('first', 'consolidation')),
    l1_policy TEXT NOT NULL CHECK(l1_policy IN ('Chinese scaffolding allowed', 'English only')),
    learner_name TEXT,
    gold_answer_required INTEGER NOT NULL CHECK(gold_answer_required IN (0, 1)),
    warm_up_component TEXT NOT NULL,
    knowledge_component_mastery TEXT NOT NULL CHECK(json_valid(knowledge_component_mastery)),
    session_context TEXT,
    prompt TEXT NOT NULL,
    dialogue TEXT CHECK(dialogue IS NULL OR json_valid(dialogue)),
    CHECK((segment_type = 'item' AND reason IN ('A','B','C','D','E','F') AND item_position IS NOT NULL)
       OR (segment_type != 'item' AND reason = 'n/a' AND item_position IS NULL)),
    CHECK(reason NOT IN ('B','F') OR history_length IN (8,10,12)),
    CHECK(gold_answer_required = CASE WHEN segment_type = 'item' AND reason IN ('A','B','C') THEN 1 ELSE 0 END),
    CHECK(segment_type = 'item' OR required_learner_error = 'n/a'),
    CHECK((l1_policy = 'English only' AND code_mixing_pattern = 'EN')
       OR (l1_policy = 'Chinese scaffolding allowed' AND code_mixing_pattern IN ('ZH','MIXED')))
);
CREATE TABLE IF NOT EXISTS reference_response (
    id INTEGER PRIMARY KEY,
    synthesis_prompt_id INTEGER NOT NULL UNIQUE REFERENCES synthesis_prompt(id),
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS base_entry (
    sample_id TEXT PRIMARY KEY,
    reference_response_id INTEGER NOT NULL UNIQUE REFERENCES reference_response(id),
    exam_id TEXT NOT NULL,
    split TEXT NOT NULL,
    exam_item TEXT NOT NULL CHECK(json_valid(exam_item)),
    student_profile TEXT NOT NULL CHECK(json_valid(student_profile)),
    dialogue_history TEXT NOT NULL CHECK(json_valid(dialogue_history)),
    meta TEXT NOT NULL CHECK(json_valid(meta))
);
CREATE TABLE IF NOT EXISTS lora_training_data (
    id INTEGER PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES base_entry(sample_id),
    messages TEXT NOT NULL CHECK(json_valid(messages))
);
CREATE TABLE IF NOT EXISTS grpo_training_data (
    id INTEGER PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES base_entry(sample_id),
    prompt TEXT NOT NULL CHECK(json_valid(prompt)),
    hidden TEXT NOT NULL CHECK(json_valid(hidden))
);
"""


def initialize():
    TRAIN_DB.parent.mkdir(parents=True, exist_ok=True)
    USER_DB.parent.mkdir(parents=True, exist_ok=True)
    password = database_key.get_password()
    for path, schema in ((USER_DB, USER_SCHEMA), (TRAIN_DB, TRAIN_SCHEMA)):
        if path.is_file():
            with path.open("rb") as file:
                if file.read(16) == b"SQLite format 3\0":
                    raise RuntimeError("Existing plaintext database requires migration; see the database setup instructions.")
        with closing(Connection(path, password)) as connection, connection:
            connection.executescript(schema)
            if path == USER_DB:
                migrate_knowledge_item(connection)


def migrate_knowledge_item(connection):
    columns = [row["name"] for row in connection.execute("PRAGMA table_info(knowledge_item)")]
    expected = ["id", "type", "category", "name", "description", "mark", "difficulty"]
    if columns == expected:
        return

    category_expression = "category" if "category" in columns else "NULL"
    description_expression = "description" if "description" in columns else "NULL"
    mark_expression = "mark" if "mark" in columns else "NULL"
    difficulty_expression = "difficulty" if "difficulty" in columns else "NULL"
    connection.executescript(f"""
        PRAGMA foreign_keys = OFF;
        BEGIN IMMEDIATE;
        CREATE TABLE knowledge_item_migrating (
            id INTEGER PRIMARY KEY,
            type TEXT NOT NULL CHECK(type IN ('knowledge', 'strategy')),
            category TEXT,
            name TEXT NOT NULL,
            description TEXT,
            mark TEXT,
            difficulty INTEGER
        );
        INSERT INTO knowledge_item_migrating
            (id, type, category, name, description, mark, difficulty)
        SELECT id, type, {category_expression}, name, {description_expression},
               {mark_expression}, {difficulty_expression}
        FROM knowledge_item;
        DROP TABLE knowledge_item;
        ALTER TABLE knowledge_item_migrating RENAME TO knowledge_item;
        COMMIT;
        PRAGMA foreign_keys = ON;
    """)
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RuntimeError("Knowledge-item migration left invalid foreign-key references.")


@contextmanager
def connect():
    connection = Connection(TRAIN_DB, database_key.get_password(), USER_DB)
    try:
        with connection:
            yield connection
    finally:
        connection.close()
