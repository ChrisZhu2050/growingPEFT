# 02 - SQLite Database Design

Proposed database: `User_Agent`. This document describes the design only.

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
