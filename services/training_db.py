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
CREATE TABLE IF NOT EXISTS question_type (
    id INTEGER PRIMARY KEY,
    section TEXT NOT NULL,
    type TEXT NOT NULL,
    description TEXT,
    UNIQUE (section, type)
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY,
    section TEXT NOT NULL CHECK(section IN ('Listening', 'Language Form and Meaning', 'Reading')),
    content TEXT,
    audio_data BLOB,
    audio_filename TEXT,
    audio_mime_type TEXT,
    difficulty INTEGER CHECK(difficulty BETWEEN 1 AND 10),
    context TEXT CHECK(context IN ('practice', 'mock')),
    amount INTEGER NOT NULL DEFAULT 0 CHECK(amount >= 0)
);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY,
    section TEXT NOT NULL CHECK(section IN ('Listening', 'Language Form and Meaning', 'Reading')),
    question_type TEXT NOT NULL,
    passage_id INTEGER REFERENCES passages(id) ON DELETE RESTRICT,
    question TEXT NOT NULL,
    option_a TEXT NOT NULL,
    option_b TEXT NOT NULL,
    option_c TEXT NOT NULL,
    option_d TEXT NOT NULL,
    correct_answer TEXT NOT NULL CHECK(correct_answer IN ('A', 'B', 'C', 'D')),
    knowledge_point_id INTEGER NOT NULL REFERENCES knowledge_item(id),
    explanation TEXT NOT NULL,
    verified INTEGER NOT NULL DEFAULT 1 CHECK(verified IN (0, 1))
);
CREATE TABLE IF NOT EXISTS question_type_mapping (
    question_id INTEGER PRIMARY KEY REFERENCES questions(id) ON DELETE CASCADE,
    question_type_id INTEGER NOT NULL REFERENCES question_type(id)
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
                migrate_question_review(connection)
                migrate_question_types(connection)
                context_added = migrate_passage_metadata(connection)
                migrate_passage_audio(connection)
                migrate_question_passages(connection)
                if context_added:
                    connection.execute(
                        "UPDATE passages SET context = 'practice' WHERE context IS NULL"
                    )
                synchronize_passage_amounts(connection)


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


def migrate_question_review(connection):
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(questions)")}
    if "verified" not in columns:
        connection.execute(
            "ALTER TABLE questions ADD COLUMN verified INTEGER NOT NULL DEFAULT 1 CHECK(verified IN (0, 1))"
        )


def migrate_question_types(connection):
    columns = [
        row["name"] for row in connection.execute(
            "PRAGMA table_info(question_type)"
        )
    ]
    if "description" not in columns:
        connection.execute("ALTER TABLE question_type ADD COLUMN description TEXT")

    connection.executescript("""
        INSERT OR IGNORE INTO question_type (section, type)
        SELECT DISTINCT section, question_type FROM questions;
        INSERT OR IGNORE INTO question_type_mapping (question_id, question_type_id)
        SELECT q.id, qt.id
        FROM questions AS q
        JOIN question_type AS qt
          ON qt.section = q.section AND qt.type = q.question_type;
    """)


def migrate_passage_metadata(connection):
    columns = {row["name"] for row in connection.execute("PRAGMA table_info(passages)")}
    if "difficulty" not in columns:
        connection.execute(
            "ALTER TABLE passages ADD COLUMN difficulty INTEGER "
            "CHECK(difficulty BETWEEN 1 AND 10)"
        )
    context_added = "context" not in columns
    if context_added:
        connection.execute(
            "ALTER TABLE passages ADD COLUMN context TEXT "
            "CHECK(context IN ('practice', 'mock'))"
        )
    if "amount" not in columns:
        connection.execute(
            "ALTER TABLE passages ADD COLUMN amount INTEGER NOT NULL DEFAULT 0 "
            "CHECK(amount >= 0)"
        )
    return context_added


def migrate_passage_audio(connection):
    columns = {row["name"]: row for row in connection.execute("PRAGMA table_info(passages)")}
    if (all(name in columns for name in ("audio_data", "audio_filename", "audio_mime_type"))
            and not columns["content"]["notnull"]):
        return

    audio_columns = [
        name if name in columns else "NULL"
        for name in ("audio_data", "audio_filename", "audio_mime_type")
    ]
    connection.execute("PRAGMA foreign_keys = OFF")
    try:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            for name in (
                "question_passage_section_insert", "question_passage_section_update",
                "passage_section_matches_questions",
            ):
                connection.execute(f"DROP TRIGGER IF EXISTS {name}")
            connection.execute("""
                CREATE TABLE passages_migrating (
                    id INTEGER PRIMARY KEY,
                    section TEXT NOT NULL CHECK(section IN ('Listening', 'Language Form and Meaning', 'Reading')),
                    content TEXT,
                    audio_data BLOB,
                    audio_filename TEXT,
                    audio_mime_type TEXT,
                    difficulty INTEGER CHECK(difficulty BETWEEN 1 AND 10),
                    context TEXT CHECK(context IN ('practice', 'mock')),
                    amount INTEGER NOT NULL DEFAULT 0 CHECK(amount >= 0)
                )
            """)
            connection.execute(f"""
                INSERT INTO passages_migrating (
                    id, section, content, audio_data, audio_filename, audio_mime_type,
                    difficulty, context, amount
                )
                SELECT id, section, content, {", ".join(audio_columns)},
                       difficulty, context, amount
                FROM passages
            """)
            connection.execute("DROP TABLE passages")
            connection.execute("ALTER TABLE passages_migrating RENAME TO passages")
            if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise RuntimeError("Passage audio migration left invalid foreign-key references.")
    finally:
        connection.execute("PRAGMA foreign_keys = ON")


def migrate_question_passages(connection):
    columns = [
        row["name"] for row in connection.execute(
            "PRAGMA table_info(questions)"
        )
    ]
    if "passage_id" not in columns:
        connection.execute(
            "ALTER TABLE questions ADD COLUMN passage_id INTEGER "
            "REFERENCES passages(id) ON DELETE RESTRICT"
        )

    if "passage" in columns:
        legacy_rows = connection.execute(
            """SELECT id, section, passage FROM questions
               WHERE passage_id IS NULL
                 AND (section = 'Language Form and Meaning'
                      OR (passage IS NOT NULL AND trim(passage) != ''))
               ORDER BY id"""
        ).fetchall()
        for row in legacy_rows:
            cursor = connection.execute(
                "INSERT INTO passages (section, content) VALUES (?, ?)",
                (row["section"], row["passage"] if row["passage"] and row["passage"].strip() else None),
            )
            connection.execute(
                "UPDATE questions SET passage_id = ? WHERE id = ?",
                (cursor.lastrowid, row["id"]),
            )
        connection.execute("ALTER TABLE questions DROP COLUMN passage")
    else:
        legacy_rows = connection.execute(
            """SELECT id, section, NULL AS passage FROM questions
               WHERE section = 'Language Form and Meaning' AND passage_id IS NULL
               ORDER BY id"""
        ).fetchall()
        for row in legacy_rows:
            cursor = connection.execute(
                "INSERT INTO passages (section, content) VALUES (?, NULL)",
                (row["section"],),
            )
            connection.execute(
                "UPDATE questions SET passage_id = ? WHERE id = ?",
                (cursor.lastrowid, row["id"]),
            )

    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS question_passage_section_insert
           BEFORE INSERT ON questions
           WHEN NEW.passage_id IS NOT NULL
            AND NOT EXISTS (
                SELECT 1 FROM passages
                WHERE id = NEW.passage_id AND section = NEW.section
            )
           BEGIN SELECT RAISE(ABORT, 'Passage section must match question section'); END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS question_passage_section_update
           BEFORE UPDATE OF passage_id, section ON questions
           WHEN NEW.passage_id IS NOT NULL
            AND NOT EXISTS (
                SELECT 1 FROM passages
                WHERE id = NEW.passage_id AND section = NEW.section
            )
           BEGIN SELECT RAISE(ABORT, 'Passage section must match question section'); END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS question_passage_required_insert
           BEFORE INSERT ON questions
           WHEN NEW.section = 'Language Form and Meaning' AND NEW.passage_id IS NULL
           BEGIN SELECT RAISE(ABORT, 'Language Form and Meaning questions require a passage'); END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS question_passage_required_update
           BEFORE UPDATE OF passage_id, section ON questions
           WHEN NEW.section = 'Language Form and Meaning' AND NEW.passage_id IS NULL
           BEGIN SELECT RAISE(ABORT, 'Language Form and Meaning questions require a passage'); END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS passage_section_matches_questions
            BEFORE UPDATE OF section ON passages
            WHEN EXISTS (
                SELECT 1 FROM questions
                WHERE passage_id = OLD.id AND section != NEW.section
            )
            BEGIN SELECT RAISE(ABORT, 'Passage section must match linked question sections'); END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS passage_amount_after_question_insert
           AFTER INSERT ON questions
           WHEN NEW.passage_id IS NOT NULL
           BEGIN
               UPDATE passages
               SET amount = (SELECT COUNT(*) FROM questions WHERE passage_id = NEW.passage_id)
               WHERE id = NEW.passage_id;
           END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS passage_amount_after_question_delete
           AFTER DELETE ON questions
           WHEN OLD.passage_id IS NOT NULL
           BEGIN
               UPDATE passages
               SET amount = (SELECT COUNT(*) FROM questions WHERE passage_id = OLD.passage_id)
               WHERE id = OLD.passage_id;
           END"""
    )
    connection.execute(
        """CREATE TRIGGER IF NOT EXISTS passage_amount_after_question_update
           AFTER UPDATE OF passage_id ON questions
           WHEN NEW.passage_id IS NOT OLD.passage_id
           BEGIN
               UPDATE passages
               SET amount = (SELECT COUNT(*) FROM questions WHERE passage_id = OLD.passage_id)
               WHERE id = OLD.passage_id;
               UPDATE passages
               SET amount = (SELECT COUNT(*) FROM questions WHERE passage_id = NEW.passage_id)
               WHERE id = NEW.passage_id;
           END"""
    )


def synchronize_passage_amounts(connection):
    connection.execute(
        """UPDATE passages
           SET amount = (
               SELECT COUNT(*) FROM questions WHERE questions.passage_id = passages.id
           )"""
    )


@contextmanager
def connect():
    connection = Connection(TRAIN_DB, database_key.get_password(), USER_DB)
    try:
        with connection:
            yield connection
    finally:
        connection.close()
