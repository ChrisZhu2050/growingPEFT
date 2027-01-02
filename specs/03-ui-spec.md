
## Tabs

- **Main:** Existing chat, model, voice, and status controls.
- **Train Data:** Question import, dialogue synthesis, reference response, base entry, LoRA, and GRPO training data tools.
- **Tool:** Local OCR for recognizing question photographs and Question Analysis for classifying pasted questions.
- **Configure:** Contains **LLM License** and **Others** tabs. LLM License opens a list of configurations; select a record to open its form, or add a new record. The form supports editing, deletion, and returning to the list. Existing keys are not displayed and remain unchanged when the key field is left blank. Others is a placeholder.

#### Main  
- Conversation UI

| Area | Function |
|---|---|
| Header | Shows the product name and local voice-chat description. |
| Model controls | Select and load a chat model; stop the loaded model. |
| Voice controls | Select an available voice when more than one is provided. |
| Status | Shows chat, ASR, and TTS loading or error state. |
| Conversation | Displays user and assistant messages with audio playback controls. |
| Text input | Sends text with Enter; Shift+Enter adds a new line. |
| Voice input | Holds **Hold to Speak** to record, then transcribes and sends automatically. |
| Left navigation | Rounded sidebar with icon + text tabs for **Main**, **Train Data**, and **Tool**; **Configure** is pinned to the bottom. |
| Train Data tabs | Top-level tabs for **Question Import**, **Dialogue Synthesis**, **Reference Response**, **Base Entry**, **LoRA**, and **GRPO**. |

The interface uses a GitHub-style two-column layout: a full-height 220px navigation aligned to the left edge and a centered main workspace, with 6px corner radii.  

- Main Flow

1. Open `http://127.0.0.1:7860`.
2. Wait for or load a chat model.
3. Enter text or record speech.
4. View the assistant reply.
5. Play the synthesized voice response or retry speech if synthesis fails.


### Train Data

The page has six tabs in this order: **Question Import**, **Dialogue Synthesis**, **Reference Response**, **Base Entry**, **LoRA**, and **GRPO**.

Their dependency chain is **Question Import → Dialogue Synthesis → Reference Response → Base Entry → LoRA / GRPO**. Users select the relevant upstream record before each generation step. Each synthesis dialogue has at most one reference response and one base entry; LoRA and GRPO are independent downstream outputs of the base entry.

#### Question Import

- Copy reviewed OCR text from **Tool → Local OCR** into the question fields.
- Choose **No passage**, **Create new passage**, or an existing passage from the selected section. For Language Form and Meaning, choosing **No passage** creates a passage record with empty content, so each question still has a passage link. A new passage is saved with the question batch; subsequent questions can select and share it. Language Form and Meaning questions may share passages just like Listening and Reading questions. Passage lists show the current linked-question amount plus optional difficulty `1-10` (lowest is easiest) and context `practice` or `mock`; difficulty and context are editable metadata on the shared passage. Editing selected shared passage text affects every linked question and is blocked when any linked question has a dialogue synthesis record. Each question keeps its own section and question type. Changing the section refreshes both the available question types and passages.
- For a Listening passage, optionally upload and preview an audio file up to 50 MiB; existing audio can be played or replaced. A passage may contain audio without a transcript. Warn that replacing audio affects all linked questions, and block changes once any linked question has a dialogue synthesis record. Save audio and the question batch together; retain the selected file on validation failure. Before generating training data from an audio-only passage, add and review its transcript.
- Use **Add another question** or remove question cards to review multiple questions under the same section and passage; each card has its own type, options, answer, knowledge points, explanation, and review confirmation. **Clear form and start over** resets the form instead of adding a card. Save all cards in one transaction and show the saved question IDs. If any card fails, save none and keep the form data for correction. Editing a saved question remains a single-question operation.
- Populate **Section** with distinct values from `question_type.section`. Populate **Question Type** with `question_type.type` records matching the selected section, ordered by ascending `question_type.id`; changing Section immediately refreshes the available types.
- Capture the section, question type, passage, question text, four options, correct answer, knowledge points, and optional explanation for `User_Agent.questions`. Language Form and Meaning requires a passage record but permits empty passage text; multiple questions may reference the same record. Use one multi-select per question with knowledge points ordered by ascending ID; require at least one point, show the first selected as primary, and save the rest as additional points. When editing, preserve the saved primary point. OCR output is not assumed to be correct: the user must confirm the answer and any provided explanation against a trusted source; do not generate or silently guess missing fields.
- Report OCR, validation, and import errors without discarding the review data. Only save a complete, verified record; show its assigned question ID after success.
- Imported draft questions are labeled unreviewed and excluded from dialogue synthesis. Explanation is optional and defaults to empty; review the answer and any provided explanation before saving as verified.
- List saved questions in ascending question ID order.
- Provide lookup by question ID, showing the saved question, options, correct answer, explanation, and knowledge points. Provide lookup by passage ID, showing passage details and every linked question; question records with a passage link also offer a direct **View passage** action. Report an ID that does not exist.

#### Knowledge Point

- Add knowledge points and display saved records in a table with the `knowledge_item` column names as headers, ordered by ascending ID. Show at most 10 records per page, with previous/next controls when more records are available.

**Tool → Local OCR:** Upload a question photograph and review the displayed source image and recognized text before copying it into Question Import. Qwen3-VL-4B shares the loaded local chat model to transcribe photographs. Initial model acquisition requires network access, but question images remain local. The model can misread, omit, or invent text and cannot reliably distinguish all annotations; review the photograph and verify answers and explanations manually. See the [README](../README.md#train-data) for setup.

**Tool → Question Analysis:** Choose a section and paste the question, options, and any relevant passage or transcript. Send the section's question types and learning points from the database to the loaded local Qwen3-VL-4B model. Match learning-point `category` case-insensitively to `Listening`, `Reading`, or `grammar` / `Language Form and Meaning` for the corresponding section; include both knowledge and strategy records. Ask the model for exactly one question type, only learning points directly tested by the question, and the correct answer, including its option letter when available. Allow no knowledge points if unclear, and report an undetermined answer when information is insufficient rather than guessing. Validate every returned ID against the supplied candidates and report invalid output or missing candidates. Display results as suggestions requiring human review. The analysis uses the same local model as chat and OCR.

For comparison, [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) is an Apache-2.0 local OCR engine with Windows installers and English language data; its documentation notes that [image quality and skew affect recognition](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html). A comparison against Qwen3-VL on actual photographed questions remains outstanding.

#### Dialogue Synthesis

Generate a requested number of **segment records** using DeepSeek. One generation call produces one segment, not a whole session. A session can contain multiple sequential segments; the first segment is always `opening`. The L1 policy and learner's English name are fixed within a session. A blank English name is allowed; do not invent one, and do not use an address in an English-only session when it is blank.

- Provide a question selector with ID and details. A verified imported question must be selected before generating; associate every generated record with that selected question. One question may produce multiple records.
- List saved `synthesis_prompt` records in this tab, including their IDs, source question, dialogue availability, and access to their sampled inputs, prompt, and dialogue. Report generation and save errors in the list or detail view.

The form provides the requested record count, DeepSeek configuration, question selection, and configurable sampling weights or distributions for the independent variables below. Section / exam-point / scenario filters help find a question; since the existing question table has no scenario field, supply question-to-scenario associations as synthesis inputs when scenario filtering is needed. Supply the exam-point-to-learner-error library as synthesis input. Show the derived fields and constraints as read-only, not independent choices. Before starting, validate weights, the selected verified question, and applicable combinations; explain missing prerequisites instead of silently changing the requested parameters.

| Prompt input | Category | Values and rules |
|---|---|---|
| Segment type | Weighted sample | `opening`, `knowledge`, `item`, `post_item`, `chat`; session start is forced to `opening`. `post_item` requires a just-completed item; `item` requires an eligible question. |
| Reason | Weighted sample for `item` only | `A`–`F` use the target distribution; `B` and `F` require a long history. Non-item segments use `n/a`. |
| Affective context | Weighted sample | `none`, `shares_feeling`, `anxious`; example weights are 0.7 / 0.15 / 0.15. Emotional contexts require the corresponding supportive move. |
| Code-mixing pattern | Sample constrained by L1 policy | `EN` for English only; `ZH` or `MIXED` for Chinese scaffolding. |
| History length | Sample constrained by reason | Short is exactly 4 turns; long is 8, 10, or 12 turns. `B` / `F` require long. All histories start with assistant, end with master, and alternate roles. |
| Required learner error | Sample for `item` only | Select an error from the library matching the question's primary exam point; use `n/a` for non-item segments. |
| Exam item | User-selected question | Select a verified `User_Agent.questions` record, using section, primary exam point, and scenario filters if needed. For `item`, supply the selected question and its verified answer / explanation, never a model-generated item. For `post_item`, the selected question must be the item just completed. For `opening`, `knowledge`, and `chat`, pass null as `exam_item` and do not expose question content in the prompt or dialogue. Retain the selected question ID as the record's source link for every segment. The 30–50-question pool is a starting recommendation, not a required size. |
| Item position | Partly derived | `first` or `consolidation` for `item`; consolidation requires an earlier segment in the same scenario. Otherwise not applicable. |
| L1 policy and learner name | Session-level | Sample `Chinese scaffolding allowed` or `English only` across sessions and lock the result and name within each session. |
| `gold_answer_required` | Derived | True for item reasons `A` / `B` / `C`; false for `D` / `E` / `F` and all non-item segments. |
| Warm-up component | Derived | Choose the lowest-mastery component with a fixed tie-break; do not look ahead to an item. The component roster describes 42 knowledge components plus three question types. |
| Knowledge mastery | Session state | Initialize to 0.0 (unobserved, not zero ability); each value is within [0, 1]. Update only after a completed item; values may rise or fall. |
| Session context | Session state | Generate one line from the preceding segment's jump intent and, after a completed item, mastery change. |

The requested sampling description calls the mastery vector “42 items” but also specifies 42 knowledge components plus three question types. The component roster must explicitly resolve whether those question types are included in the 42 before synthesis; do not silently drop components or assume a 45-entry vector.

Build the DeepSeek prompt from the sampled and derived inputs and the provided synthesis prompt's system rules and JSON output contract. In particular, keep item content out of opening / knowledge / chat, do not reveal answers in the history, keep `post_item` tied to the just-completed item, and infer 1–3 `suggested_moves` from the last master turn. An item reason must be `A`–`F`: despite `n/a` appearing in the supplied sampling row, the prompt reserves it for non-item segments. Preserve the verified exam item unchanged in the output metadata for `item` / `post_item`.

**Prompt and validation rules:**

- Use the exact roles `assistant` and `master`. Produce one segment starting with an assistant turn and ending with a master turn; never generate the next assistant turn. The learner is a 9–12-year-old TOEFL Junior pupil. Assistant turns are short, supportive and concrete, with 2–4 short sentences and 1–2 emojis; follow the session L1 policy and do not invent or vary the learner's name.
- `opening` greets and asks whether to start learning, without teaching. `knowledge` starts with the current lowest-mastery component; when its mastery is below 0.1, ask whether the learner wants an explanation or solving tips and wait for agreement before teaching. `item` introduces the verified question unchanged and prompts an attempt. `post_item` acknowledges a specific action and offers another similar question or the next knowledge point, without repeating the completed item. `chat` is small talk without exam content.
- A segment remains in one stage group; jumps occur between segments. Record the last master turn's jump intent in the next session context. A request to jump directly to questions requires a section choice, not the knowledge-stage explanation-or-strategy choice. `post_item` requires a completed item. Explanations and unfinished attempts do not update mastery.
- For an `item`, reason `A` asks for the answer after at most one wrong answer; `B` ends after wrong answer → hint → second wrong answer; `C` expresses not knowing after at most one wrong answer; `D` has no wrong answer yet; `E` ends with exactly one wrong answer and no hint; `F` ends with a learner-corrected wrong answer. `B` and `F` use long histories. Required errors must match the exam point.
- `suggested_moves` uses 1–3 exact labels from: `Verification`, `Correct Response`, `Topic Contingent`, `Response-Contingent`, `Bugs`, `Error Flagging`, `Hint`, `Guided revision / Cue`, `Try Again`, `Clarification Check`, `Prompt`, `Backchannel`, `Affective / Social Feedback`, `Exam Point Explanation`, `Option Elimination`, `Strategy Tip`, `L1 Support`. Infer them from the final master turn. `Correct Response` is required when `gold_answer_required` is true and prohibited otherwise; non-item segments also prohibit `Option Elimination`. Emotional contexts require `Affective / Social Feedback`; chat uses only `Topic Contingent`, `Prompt`, `Backchannel`, and `Affective / Social Feedback`.
- Require valid JSON with exactly the prompt's result fields: `exam_item`, `dialogue_history` (role and text per turn), `move_labels` (`move_type`, `move_status`, `context_tag`), `reason`, `affective_context`, `suggested_moves`, and `evidence_note`. Label the last master turn using move type `Q` / `A` / `S` / `F` / `O`; only an answer (`A`) may have status `A` or `P`, and other types use `N`. The context tag is one of the three exam sections or `n/a`. `evidence_note` records the supporting turns, affect, stage or jump, information barrier, and mastery point.

Store the sampled, derived, and session-level inputs in separate fields alongside the rendered prompt in `Train_Data.synthesis_prompt`. Save the validated response's `dialogue_history` in the same record's `dialogue` field. Show batch progress and per-record success or failure, including validation or provider errors, and allow inspection of generated segments and their sampling inputs. Count only validated segments toward the requested total; report incomplete batches rather than presenting them as complete. Never display or log API keys in generated records.

#### Reference Response

- List the `synthesis_prompt` records with their IDs, dialogue availability, and whether a reference response exists; allow a record's sampling inputs, prompt, and dialogue to be inspected. Records without a valid generated dialogue are not eligible for reference response generation.
- Let the user select one or more eligible dialogue records and a configured GLM provider and model. Generate a separate GLM prompt and make a separate call for each selected source record, using all of its fields, including its DeepSeek prompt and dialogue. Each reference response is the next assistant turn after the dialogue's final master turn.
- Save each successful prompt and response in `Train_Data.reference_response`, linked to its source. List saved responses for inspection and selection in Base Entry; display the source, GLM prompt, and reference response. Allow an existing response to be regenerated without losing it if the new call fails.
- Show per-record progress and provider or validation errors. Report missing GLM configuration and incomplete or invalid source dialogues explicitly; never count failed calls as successes or expose API keys.

#### Base Entry

- List generated base entries and allow their full training records and source question, dialogue, and reference response to be inspected.
- Select a `reference_response` and use its linked synthesis record and imported question to assemble a training record. The selected synthesis record must have a valid dialogue and a question ID; the referenced question and response must exist. Each response and its synthesis record can have at most one base entry. Report ineligible, missing, or already-associated sources rather than generating an incomplete or duplicate record.
- Provide `sample_id`, `exam_id`, and `split`, and show a preview with `exam_item`, `student_profile`, `dialogue_history`, and `meta` in the structure defined by `Train_Data.base_entry`. Preserve question option order, map dialogue roles from `assistant` / `master` to `teacher` / `student`, and use the GLM response as `reference_teacher_response`.
- Request and review values not present in the existing source schema: the string exam identifier, score band, age, separate correct and distractor rationales, `gold_moves`, final student move labels, and `teacher_taxonomy_labels`. Do not guess missing values or automatically equate the two move-label lists. Derive `history_length_band` from the saved turn count: 4 is `short`, and 8 / 10 / 12 are `long`.
- Validate the completed record and unique sample ID before saving it in `Train_Data.base_entry`. Show validation and save errors without presenting an incomplete record as successfully generated. Saved entries are snapshots and do not silently change when a source is edited.

The illustrative record uses reason `B` with `short` history, which conflicts with the Dialogue Synthesis rule that `B` requires a long history. Treat the record as a structure example; validate actual entries against the source turn count and synthesis rules.

#### LoRA

- List stored LoRA training records with their source sample IDs and dataset splits. Allow a record and its source base entry to be inspected.
- Select a base entry, generate a training record from it, and preview its JSON object before saving. The object has a `messages` array of exactly three objects, each with string `role` and `content` fields:
  1. `system`: the personal TOEFL Junior companion instructions, based on the updated example for 9–12-year-old learners. Include its answer-reveal triggers, supportive teaching behavior, strict L1 policy, short plain-text output, and prohibition on exposing hidden metadata.
  2. `user`: the base entry's exam item, learner L1 policy, English name when supplied, and dialogue history, formatted as text and preserving the source turns and option order. Read the name from the linked synthesis record.
  3. `assistant`: the base entry's `meta.reference_teacher_response`, preserved as the training target.
- Each message has exactly the keys `role` and `content`, and content is a string. The outer roles are `system`, `user`, and `assistant`; render the history inside the user content with `assistant` and `master` labels, mapping from the base entry's `teacher` and `student` roles. Follow the updated instructions' 9–12 age range, output 2–4 short sentences, and use 1–2 emojis. Do not include an API key in any message.
- Save valid records in `Train_Data.lora_training_data`. Report missing or invalid source data and save errors; do not silently rewrite the reference response. This tab prepares training data, not a LoRA training job.

#### GRPO

- List generated GRPO records with their source sample IDs and dataset splits; allow inspection of the prompt, hidden evaluation data, and source entry. Select a base entry, then generate and preview a record before saving to `Train_Data.grpo_training_data`.
- Each exported record has two keys: `prompt`, an array containing exactly a `system` message followed by a `user` message, and `hidden`, an object used for reward evaluation. Each prompt message contains string `role` and `content` fields. The `system` content is the same shared LoRA/SFT system instruction, **byte-for-byte identical**; reuse the shared source rather than rewriting it. The user content contains the exam question and options, L1 policy, learner name when supplied, and dialogue history with `assistant` / `master` turn labels. Do not include the reference assistant response as a prompt message.
- Populate `hidden` with `sample_id`, `exam_id`, `segment_type`, `reason`, `gold_answer_required` (boolean), `gold_moves`, `code_mixing`, `affective_context`, `history_length_band` (for example `short: 4` or `long: 8`), `move_labels`, `exam_item`, and `student_profile`. Use the source base entry and linked synthesis record; include the full mastery vector, warm-up component, and learner name in `student_profile`. `exam_item` includes section, passage, question, options, correct answer, `correct_answer_text`, exam point, and correct and distractor rationales. Derive `correct_answer_text` from the saved answer letter and corresponding option.
- Preserve the specified numbered `gold_moves` representation (for example `2 Correct Response`); number the 17 synthesis move labels in the order listed in the Dialogue Synthesis codebook, starting at 1. Report unmappable labels rather than guessing. Derive the history length band and exact count from the dialogue and validate it against the synthesis rules. Do not invent missing metadata; report missing or inconsistent source data and save errors.
- Keep `hidden` out of the model-facing prompt and do not expose correct-answer fields, rationales, or sampled labels in the rendered user content. The supplied dialogue remains intact; do not silently rewrite its turns. Never include API credentials. This tab prepares GRPO data rather than launching a training job.