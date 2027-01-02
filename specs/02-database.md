# 02 - SQLite Database Design

Both local databases use SQLCipher. The password unlocks the files, not a SQLite administrator account; Windows DPAPI protects the locally stored key. Migration retains plaintext backups, which require separate protection or manual removal after verification. See the [database setup instructions](../README.md#database-protection).

Text fields and JSON content support Chinese and other Unicode characters.

### Database: `User_Agent`

## 1. `users`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | TEXT | Primary key; 16 characters | User ID. |
| `english_name` | TEXT | NOT NULL | User's English name. |
| `teaching_language` | TEXT | NOT NULL; `zh` or `en` | Preferred teaching language: Chinese or English. |
| `age` | INTEGER | Optional; non-negative | User's age. |

## 2. `knowledge_item`

Knowledge points and problem-solving strategies are maintained in one table.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Learning point ID. |
| `type` | TEXT | NOT NULL; `knowledge` or `strategy` | Kind of learning point. |
| `category` | TEXT | Optional | Learning point category, such as grammar, vocabulary, or reading detail. |
| `name` | TEXT | NOT NULL | Knowledge point or strategy name. |
| `description` | TEXT | Optional | Explanation of the point or strategy. |
| `mark` | TEXT | Optional | Mark or label associated with the knowledge point or strategy. |
| `difficulty` | INTEGER | Optional | Difficulty rating for the knowledge point or strategy. |

## 3. `user_knowledge_mastery`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `user_id` | TEXT | Primary key; foreign key to `users.id` | User. |
| `knowledge_item_id` | INTEGER | Primary key; foreign key to `knowledge_item.id` | Knowledge point or strategy. |
| `mastery` | REAL | NOT NULL; `0 <= mastery <= 1` | Assessed proficiency. |
| `updated_at` | TEXT | NOT NULL | Last assessment time, in UTC ISO 8601 format. |

The composite primary key allows one mastery record per user and learning point. No record means mastery has not yet been assessed.

## 4. `passages`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Passage ID. |
| `section` | TEXT | NOT NULL; `Listening`, `Language Form and Meaning`, or `Reading` | Exam section for the passage. |
| `content` | TEXT | Optional | Shared reading passage, reviewed listening transcript, or optional grammar context. |
| `audio_data` | BLOB | Optional | Listening audio stored in the encrypted database, up to 50 MiB. |
| `audio_filename` | TEXT | Optional | Original audio filename. |
| `audio_mime_type` | TEXT | Optional | Media type used for playback. |
| `difficulty` | INTEGER | Optional; `1 <= difficulty <= 10` | Passage difficulty, where `1` is easiest and `10` is hardest. |
| `context` | TEXT | Optional; `practice` or `mock` | Whether the passage is used for practice or a mock exam. |
| `amount` | INTEGER | NOT NULL; `amount >= 0`; default `0` | Number of questions currently linked to the passage. |

One passage belongs to one section and may be associated with multiple questions in that section. Its content and audio are stored once. Reading passages must have text; Listening passages must have text or audio; Language Form and Meaning passages may have null content. Audio and its filename and media type are saved together. Existing text-only passages retain their content during migration.
Existing passages receive `context = practice` when the context column is added. New or explicitly updated passages may leave `difficulty` and `context` unset.
`amount` is synchronized by database triggers when linked questions are inserted, deleted, or moved to another passage. Initialization recalculates every existing passage amount from `questions` to repair older records and ensure the field matches the actual links.
Changing shared passage content or audio updates the source used by all linked questions. Block either change once any linked question has a dialogue synthesis record; downstream records remain snapshots. Audio-only listening passages require a reviewed transcript before dialogue synthesis or training data generation; the current training workflow uses text, not audio.

## 5. `questions`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Question ID. |
| `section` | TEXT | NOT NULL; `Listening`, `Language Form and Meaning`, or `Reading` | Exam section. |
| `question_type` | TEXT | NOT NULL | For example, grammar, vocabulary, or verb form. |
| `passage_id` | INTEGER | Optional; foreign key to `passages.id` | Linked passage; required for Language Form and Meaning questions. |
| `question` | TEXT | NOT NULL | Question text. |
| `option_a` | TEXT | NOT NULL | Option A. |
| `option_b` | TEXT | NOT NULL | Option B. |
| `option_c` | TEXT | NOT NULL | Option C. |
| `option_d` | TEXT | NOT NULL | Option D. |
| `correct_answer` | TEXT | NOT NULL; `A`, `B`, `C`, or `D` | Correct option. |
| `knowledge_point_id` | INTEGER | NOT NULL; foreign key to `knowledge_item.id` | Primary exam point tested by the question. |
| `explanation` | TEXT | NOT NULL; may be empty | Optional explanation of the answer and distractors. |
| `verified` | INTEGER | NOT NULL; `0` or `1`; default `1` | Whether the question, answer and any provided explanation have been reviewed. |

Questions keep their own section and type and may share a passage only within the same section; Language Form and Meaning requires a passage link, which may point to empty content, while Listening and Reading permit no passage. Imported drafts use `verified = 0` and remain unavailable for training until reviewed; migration preserves existing passage links, moves legacy passage text into separate records without merging equal text, and exposes the linked text in question details.

## 6. `question_type`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key; auto-generated | Question type record ID. |
| `section` | TEXT | NOT NULL | Exam section. |
| `type` | TEXT | NOT NULL | Question type, such as grammar, vocabulary, or verb form. |
| `description` | TEXT | Optional | Description of the question type. |

The `(section, type)` pair is unique so questions with the same classification can share one record.

## 7. `question_type_mapping`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `question_id` | INTEGER | Primary key; foreign key to `questions.id` | Question; each question can map to at most one type record. |
| `question_type_id` | INTEGER | NOT NULL; foreign key to `question_type.id` | The question's section/type classification. |

The application creates or reuses the `(section, type)` record when saving a question and updates its mapping when the question's classification changes. Initialization backfills mappings for questions already in the database.

## 8. `question_knowledge_items`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `question_id` | INTEGER | Primary key; foreign key to `questions.id` | Question. |
| `knowledge_item_id` | INTEGER | Primary key; foreign key to `knowledge_item.id` | Additional knowledge point or strategy. |

Each question has one primary point in `questions` and any additional points in `question_knowledge_items`. The composite primary key prevents duplicate additional points. The application must also ensure an additional point is not the primary point, including when either is changed. Read both locations to get all points for a question.

## 9. `user_question_results`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `user_id` | TEXT | Primary key; foreign key to `users.id` | User. |
| `question_id` | INTEGER | Primary key; foreign key to `questions.id` | Completed question. |
| `score` | REAL | NOT NULL; `0 <= score <= max_score` | Score for the latest completed attempt. |
| `max_score` | REAL | NOT NULL; greater than 0 | Maximum possible score. |
| `completed_at` | TEXT | NOT NULL | Latest completion time, in UTC ISO 8601 format. |

The composite primary key keeps one result per user and question. A new completed attempt replaces the previous result; attempt history is not retained. No record means the user has not completed that question.

Enable SQLite foreign-key enforcement on every connection. The application updates `updated_at` whenever mastery changes.

### Database: `Train_Data`  

The workflow is `User_Agent.questions` → `synthesis_prompt` → `reference_response` → `base_entry` → `lora_training_data` / `grpo_training_data`. One selected question may produce multiple synthesis records. Each synthesis record has at most one reference response, and each reference response has at most one base entry; incomplete stages have no downstream record yet.

## 1. `config`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `provider` | TEXT | Primary key | Online LLM provider name, for example `DeepSeek`. |
| `license_key` | TEXT | NOT NULL | API license key or credential used to call the provider. Store it encrypted at rest when possible. |
| `base_url` | TEXT | NOT NULL | Provider API base URL. |
| `model` | TEXT | Optional | Default model name for API calls. |
| `updated_at` | TEXT | NOT NULL | Last update time, in UTC ISO 8601 format. |

The primary key allows one credential configuration per provider. A provider configuration can be replaced or deleted, but API license keys must not be written to logs or exported in unredacted form.

## 2. `synthesis_prompt`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Sampling record ID. |
| `segment_type` | TEXT | NOT NULL; `opening`, `knowledge`, `item`, `post_item`, or `chat` | Sampled segment type. |
| `reason` | TEXT | NOT NULL; `A`–`F` or `n/a` | Sampled for item segments; `n/a` otherwise. |
| `affective_context` | TEXT | NOT NULL; `none`, `shares_feeling`, or `anxious` | Sampled emotional context. |
| `code_mixing_pattern` | TEXT | NOT NULL; `EN`, `MIXED`, or `ZH` | Sampled language pattern, constrained by L1 policy. |
| `history_length` | INTEGER | NOT NULL; `4`, `8`, `10`, or `12` | Sampled number of dialogue turns. |
| `required_learner_error` | TEXT | NOT NULL | Error sampled for the question's exam point; `n/a` for non-item segments. |
| `question_id` | INTEGER | NOT NULL | Selected source question ID in `User_Agent.questions`. |
| `scenario` | TEXT | Optional | Scenario associated with the selected question when provided. |
| `item_position` | TEXT | `first` or `consolidation` for `item`; null otherwise | Position of the item in the scenario. |
| `l1_policy` | TEXT | NOT NULL; `Chinese scaffolding allowed` or `English only` | Session-level language policy. |
| `learner_name` | TEXT | Optional | Learner's English name, fixed within the session. |
| `gold_answer_required` | INTEGER | NOT NULL; `0` or `1` | Derived from segment type and reason, not independently sampled. |
| `warm_up_component` | TEXT | NOT NULL | Derived lowest-mastery component. |
| `knowledge_component_mastery` | TEXT | NOT NULL; valid JSON object | Component names and their mastery values before this segment. |
| `session_context` | TEXT | Optional | One-line context derived from the preceding segment and mastery change. |
| `prompt` | TEXT | NOT NULL | Complete rendered prompt corresponding to these variables. |
| `dialogue` | TEXT | Optional; valid JSON array when present | DeepSeek's generated `dialogue_history`, with `role` and `text` for each turn. |

The local SQLite schema implements this table. Each row stores one set of sampled variables, the derived and session-level inputs, the corresponding DeepSeek prompt, and the resulting dialogue. `dialogue` is null until a valid response is received; validate the response before saving its `dialogue_history`. The mastery vector remains a JSON object because it contains multiple component-value pairs; each value must be between 0 and 1.

For `item` segments, reason is `A`–`F`, an item position is required, and the learner error must match the selected question's primary exam point. For `post_item`, the selected question must be the just-completed question. `question_id` links every segment to its selected source question, but the model input `exam_item` is null for `opening`, `knowledge`, and `chat` so that question content does not leak into those segments. Reasons `B` and `F` require a long history (8, 10, or 12 turns). Set `gold_answer_required` to `1` only for item reasons `A`, `B`, and `C`; otherwise set it to `0`. Consolidation requires an earlier segment in the same scenario. Validate these and the remaining relationships according to the Dialogue Synthesis UI specification.

Questions remain solely in the existing `User_Agent.questions` table. The application verifies the selected question exists; SQLite cannot enforce a foreign key across databases. Prevent deletion of a question while synthesis records reference it, or report a missing question explicitly if it was removed externally. None of the sampled variables or the prompt may contain API credentials.

## 3. `reference_response`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Reference response record ID. |
| `synthesis_prompt_id` | INTEGER | NOT NULL; unique; foreign key to `synthesis_prompt.id` | Source synthesis record. |
| `model` | TEXT | NOT NULL | GLM model used to generate the reference response. |
| `prompt` | TEXT | NOT NULL | Complete rendered prompt sent to GLM for this source record. |
| `response` | TEXT | NOT NULL | Reference response returned by GLM. |

The local SQLite schema implements this table. Generate one reference response per eligible `synthesis_prompt` record. Construct its GLM prompt from **all fields** of that source record, including the sampled and derived values, DeepSeek prompt, and generated dialogue. A source must have a valid, non-null `dialogue` before generation. The generated reference response is the next assistant turn after the final master turn in that dialogue.

Save the source ID, GLM model, rendered prompt, and nonempty response together after a successful call. A failed or invalid generation must be reported and must not overwrite an existing response. Regenerating a record replaces its existing reference response only after the new call succeeds. Enable SQLite foreign-key enforcement on every Train Data connection, and prevent deletion of a synthesis record while its reference response exists. Neither prompt nor response may contain API credentials.

## 4. `base_entry`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `sample_id` | TEXT | Primary key | Unique training sample ID. |
| `reference_response_id` | INTEGER | NOT NULL; unique; foreign key to `reference_response.id` | Source reference response; its synthesis record supplies the dialogue and question ID. |
| `exam_id` | TEXT | NOT NULL | Exam identifier in the training record. |
| `split` | TEXT | NOT NULL | Dataset split, for example `train`. |
| `exam_item` | TEXT | NOT NULL; valid JSON object | Snapshot of the question and its explanations. |
| `student_profile` | TEXT | NOT NULL; valid JSON object | Learner profile and mastery snapshot. |
| `dialogue_history` | TEXT | NOT NULL; valid JSON array | Dialogue turns in training-record role names. |
| `meta` | TEXT | NOT NULL; valid JSON object | Reason, labels, reference response, and related metadata. |

The local SQLite schema implements this table. Generate an entry from a `reference_response`, its linked `synthesis_prompt`, and the corresponding `User_Agent.questions` record. Only source records with an existing question, valid dialogue, and reference response can produce this question-based structure. The application checks the cross-database question reference; SQLite cannot enforce it. Retain the completed fields as a snapshot; changes to source records do not silently alter an existing entry.

The unique reference response link, together with the unique `reference_response.synthesis_prompt_id`, enforces at most one base entry per reference response and synthesis record. Validate required fields and source relationships before saving, and prevent deletion of a referenced `reference_response` while an entry exists.

## 5. `lora_training_data`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | LoRA training record ID. |
| `sample_id` | TEXT | NOT NULL; foreign key to `base_entry.sample_id` | Source training base entry. |
| `messages` | TEXT | NOT NULL; valid JSON array | Generated chat messages for LoRA training. |

The local SQLite schema implements this table. Each record stores the LoRA training object as a JSON `messages` array containing exactly three objects, in order: `system`, `user`, and `assistant`. Each object has string `role` and `content` fields. The `system` content contains the tutor instructions; `user` contains the exam item, learner profile (including the English name when supplied), and dialogue history; `assistant` contains the base entry's reference response. Read the English name from the linked synthesis record when rendering the user content. The base entry supplies the dataset split. Validate the structure and required source values before saving; do not silently change the reference response. Enable foreign-key enforcement and prevent deletion of a base entry while training records reference it.

## 6. `grpo_training_data`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | GRPO training record ID. |
| `sample_id` | TEXT | NOT NULL; foreign key to `base_entry.sample_id` | Source training base entry. |
| `prompt` | TEXT | NOT NULL; valid JSON array | Model-facing `system` and `user` messages. |
| `hidden` | TEXT | NOT NULL; valid JSON object | Ground truth and metadata for reward evaluation. |

The local SQLite schema implements this table. Generate each record from a base entry and its linked synthesis data. The exported object contains only `prompt` and `hidden`; the table ID, source link, and dataset split are not included. The split comes from the base entry. Store the generated fields as a snapshot, validate them before saving, and prevent deletion of a referenced base entry.

`prompt` contains exactly two `{role, content}` objects, in order: `system` and `user`. The system content must be byte-for-byte identical to the shared LoRA/SFT system content. `hidden` contains the sample and exam IDs, segment and sampling labels, exam answer and rationales, and learner profile for reward evaluation. The full expected structure and generation rules are described in the [UI specification](./03-ui-spec.md#grpo). Do not send `hidden` to the model as part of the prompt.
