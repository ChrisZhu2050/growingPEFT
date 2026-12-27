# 02 - SQLite Database Design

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
| `name` | TEXT | NOT NULL | Knowledge point or strategy name. |
| `type` | TEXT | NOT NULL; `knowledge` or `strategy` | Kind of learning point. |
| `description` | TEXT | Optional | Explanation of the point or strategy. |

## 3. `user_knowledge_mastery`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `user_id` | TEXT | Primary key; foreign key to `users.id` | User. |
| `knowledge_item_id` | INTEGER | Primary key; foreign key to `knowledge_item.id` | Knowledge point or strategy. |
| `mastery` | REAL | NOT NULL; `0 <= mastery <= 1` | Assessed proficiency. |
| `updated_at` | TEXT | NOT NULL | Last assessment time, in UTC ISO 8601 format. |

The composite primary key allows one mastery record per user and learning point. No record means mastery has not yet been assessed.

## 4. `questions`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Question ID. |
| `section` | TEXT | NOT NULL; `Listening`, `Language Form and Meaning`, or `Reading` | Exam section. |
| `question_type` | TEXT | NOT NULL | For example, grammar, vocabulary, or verb form. |
| `passage` | TEXT | Optional | Passage or listening transcript. |
| `question` | TEXT | NOT NULL | Question text. |
| `option_a` | TEXT | NOT NULL | Option A. |
| `option_b` | TEXT | NOT NULL | Option B. |
| `option_c` | TEXT | NOT NULL | Option C. |
| `option_d` | TEXT | NOT NULL | Option D. |
| `correct_answer` | TEXT | NOT NULL; `A`, `B`, `C`, or `D` | Correct option. |
| `knowledge_point_id` | INTEGER | NOT NULL; foreign key to `knowledge_item.id` | Primary exam point tested by the question. |
| `explanation` | TEXT | NOT NULL | Why the answer is correct and each distractor is wrong. |

## 5. `question_knowledge_items`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `question_id` | INTEGER | Primary key; foreign key to `questions.id` | Question. |
| `knowledge_item_id` | INTEGER | Primary key; foreign key to `knowledge_item.id` | Additional knowledge point or strategy. |

Each question has one primary point in `questions` and any additional points in `question_knowledge_items`. The composite primary key prevents duplicate additional points. The application must also ensure an additional point is not the primary point, including when either is changed. Read both locations to get all points for a question.

## 6. `user_question_results`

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
| `question_id` | INTEGER | Optional | ID in `User_Agent.questions`; current question for `item`, just-completed question for `post_item`, otherwise null. |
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

This table is proposed; it is not yet implemented. Each row stores one set of sampled variables, the derived and session-level inputs, the corresponding DeepSeek prompt, and the resulting dialogue. `dialogue` is null until a valid response is received; validate the response before saving its `dialogue_history`. The mastery vector remains a JSON object because it contains multiple component-value pairs; each value must be between 0 and 1.

For `item` segments, reason is `A`–`F`, a question and item position are required, and the learner error must match the question's primary exam point. For `post_item`, use the just-completed question; for other non-item segments, question ID is null. Reasons `B` and `F` require a long history (8, 10, or 12 turns). Set `gold_answer_required` to `1` only for item reasons `A`, `B`, and `C`; otherwise set it to `0`. Consolidation requires an earlier segment in the same scenario. Validate these and the remaining relationships according to the Dialogue Synthesis UI specification.

Questions remain solely in the existing `User_Agent.questions` table. When a question ID is present, the application checks that it exists there; SQLite cannot enforce a foreign key across databases. None of the sampled variables or the prompt may contain API credentials.

## 3. `reference_response`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | Reference response record ID. |
| `synthesis_prompt_id` | INTEGER | NOT NULL; unique; foreign key to `synthesis_prompt.id` | Source synthesis record. |
| `model` | TEXT | NOT NULL | GLM model used to generate the reference response. |
| `prompt` | TEXT | NOT NULL | Complete rendered prompt sent to GLM for this source record. |
| `response` | TEXT | NOT NULL | Reference response returned by GLM. |

This table is proposed; it is not yet implemented. Generate one reference response per eligible `synthesis_prompt` record. Construct its GLM prompt from **all fields** of that source record, including the sampled and derived values, DeepSeek prompt, and generated dialogue. A source must have a valid, non-null `dialogue` before generation. The generated reference response is the next assistant turn after the final master turn in that dialogue.

Save the source ID, GLM model, rendered prompt, and nonempty response together after a successful call. A failed or invalid generation must be reported and must not overwrite an existing response. Regenerating a record replaces its existing reference response only after the new call succeeds. Enable SQLite foreign-key enforcement on every Train Data connection, and prevent deletion of a synthesis record while its reference response exists. Neither prompt nor response may contain API credentials.

## 4. `base_entry`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `sample_id` | TEXT | Primary key | Unique training sample ID. |
| `reference_response_id` | INTEGER | NOT NULL; foreign key to `reference_response.id` | Source reference response; its synthesis record supplies the dialogue and question ID. |
| `exam_id` | TEXT | NOT NULL | Exam identifier in the training record. |
| `split` | TEXT | NOT NULL | Dataset split, for example `train`. |
| `exam_item` | TEXT | NOT NULL; valid JSON object | Snapshot of the question and its explanations. |
| `student_profile` | TEXT | NOT NULL; valid JSON object | Learner profile and mastery snapshot. |
| `dialogue_history` | TEXT | NOT NULL; valid JSON array | Dialogue turns in training-record role names. |
| `meta` | TEXT | NOT NULL; valid JSON object | Reason, labels, reference response, and related metadata. |

This table is proposed; it is not yet implemented. Generate an entry from a `reference_response`, its linked `synthesis_prompt`, and the corresponding `User_Agent.questions` record. Only source records with an existing question, valid dialogue, and reference response can produce this question-based structure. The application checks the cross-database question reference; SQLite cannot enforce it. Retain the completed fields as a snapshot; changes to source records do not silently alter an existing entry.

Validate required fields and source relationships before saving, and prevent deletion of a referenced `reference_response` while an entry exists.

## 5. `lora_training_data`

| Column | Type | Constraints | Description |
|---|---|---|---|
| `id` | INTEGER | Primary key | LoRA training record ID. |
| `sample_id` | TEXT | NOT NULL; foreign key to `base_entry.sample_id` | Source training base entry. |
| `messages` | TEXT | NOT NULL; valid JSON array | Generated chat messages for LoRA training. |

This table is proposed; it is not yet implemented. Each record is generated from a base entry and stores the `messages` array of a training object. It contains, in order, one `system` message, one `user` message with the question, learner profile and dialogue history, and one `assistant` message containing the base entry's reference response. Each message has `role` and `content` strings. Validate the structure and required source values before saving; do not silently change the reference response. The base entry supplies the dataset split. Enable foreign-key enforcement and prevent deletion of a base entry while training records reference it.
