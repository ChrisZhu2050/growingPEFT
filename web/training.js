(() => {
  const panels = {
    knowledgeItems: document.getElementById("knowledge-point-panel"),
    ocr: document.getElementById("local-ocr-panel"),
    analysis: document.getElementById("question-analysis-panel"),
    questions: document.getElementById("question-import-panel"),
    dialogues: document.getElementById("dialogue-synthesis-panel"),
    references: document.getElementById("reference-response-panel"),
    base: document.getElementById("base-entry-panel"),
    lora: document.getElementById("lora-panel"),
    grpo: document.getElementById("grpo-panel"),
  };
  const field = (label, input, full = false) =>
    `<label class="training-field${full ? " full" : ""}"><span>${label}</span>${input}</label>`;
  const input = (name, extra = "") => `<input name="${name}" ${extra}>`;
  const area = (name, extra = "") => `<textarea name="${name}" ${extra}></textarea>`;
  const select = (name, options, extra = "") =>
    `<select name="${name}" ${extra}>${options.map(x => `<option value="${x}">${x}</option>`).join("")}</select>`;
  const block = (title, body, className = "") =>
    `<section class="training-block${className ? ` ${className}` : ""}"><h2>${title}</h2>${body}</section>`;
  const listBlock = block("Saved records", '<div class="training-list saved-records"></div>');
  const questionCard = () => `<fieldset class="question-card"><legend>Question</legend><div class="training-grid">
      ${field("Question type", '<select name="question_type" required></select>')}
      ${field("Question", area("question", "required"), true)}
      ${["a", "b", "c", "d"].map(letter => field(`Option ${letter.toUpperCase()}`, input(`option_${letter}`, "required"))).join("")}
      ${field("Correct answer", select("correct_answer", ["A", "B", "C", "D"]))}
      ${field("Knowledge points", '<select name="knowledge_ids" multiple required></select>')}
      <p class="knowledge-selection-status full" aria-live="polite"></p>
      ${field("Explanation (optional)", area("explanation"), true)}
      <label class="training-field full check-field"><span><input name="verified" type="checkbox" required> I reviewed the question, answer and any provided explanation.</span></label>
      </div><button type="button" data-action="remove-question">Remove question</button></fieldset>`;

  panels.knowledgeItems.innerHTML = block("Add knowledge point", `<form class="knowledge-form"><div class="training-grid">
    ${field("Type", select("knowledge_type", ["knowledge", "strategy"]))}
    ${field("Category", input("category", 'required placeholder="Grammar, Vocabulary, Reading detail, etc."'))}
    ${field("Name", input("knowledge_name", "required"))}
    ${field("Description", area("description", 'rows="4"'), true)}
    ${field("Mark", area("mark", 'rows="4"'), true)}
    ${field("Difficulty", input("difficulty", 'type="number" step="1"'))}
    </div><div class="training-actions"><button class="primary" type="submit">Save knowledge point</button></div></form>`, "form-block") +
    block("Saved knowledge points", '<div class="training-list saved-records"></div>');

  panels.ocr.innerHTML = block("Local OCR", `
    <div class="training-grid">
      ${field("Photograph", input("image", 'type="file" accept="image/png,image/jpeg,image/webp,image/bmp"'))}
      <img class="training-image" alt="Selected question photograph" hidden style="max-width:100%;max-height:300px">
      ${field("Recognized text", area("ocr_text"), true)}
    </div><div class="training-actions"><button type="button" data-action="ocr">Recognize locally</button>
      <span class="ocr-status" role="status" aria-live="polite"></span></div>`);
  panels.analysis.innerHTML = block("Question analysis", `<form class="analysis-form">
    <div class="training-grid">
      ${field("Section", select("section", ["Listening", "Language Form and Meaning", "Reading"]))}
      ${field("Question (include answer options and any relevant passage or transcript)", area("question", 'required maxlength="20000" rows="8"'), true)}
    </div><div class="training-actions"><button class="primary" type="submit">Analyze question</button></div>
    <p>Results are suggestions from the local model; review them before use.</p>
    <div class="analysis-result" aria-live="polite"></div></form>`);
  panels.questions.innerHTML = block("Review and save questions", `<form class="question-form"><div class="training-grid">
      ${field("Section", '<select name="section" required></select>')}
      ${field("Passage", '<select name="passage_id"></select>', true)}
      ${field("Passage text", area("passage", 'rows="5"'), true)}
      ${field("Passage difficulty (1-10)", input("passage_difficulty", 'type="number" min="1" max="10" step="1"'))}
      ${field("Passage context", select("passage_context", ["", "practice", "mock"]))}
      <div class="passage-audio full" hidden>
        <p class="passage-audio-warning"></p>
        <div class="passage-audio-existing" hidden>
          <p class="passage-audio-name"></p>
          <audio controls preload="metadata" aria-label="Existing passage audio"></audio>
        </div>
        ${field("Listening audio", input("passage_audio", 'type="file" accept=".mp3,.wav,.ogg,.webm,.mp4,.m4a,.flac,audio/mpeg,audio/wav,audio/x-wav,audio/wave,audio/ogg,audio/webm,audio/mp4,audio/x-m4a,audio/flac,audio/x-flac"'), true)}
        <p>MP3, WAV, OGG, WebM, MP4, M4A or FLAC; maximum 50 MiB. Audio is saved with the questions.</p>
        <div class="passage-audio-preview" hidden>
          <p>Selected audio preview</p>
          <audio controls preload="metadata" aria-label="Selected passage audio preview"></audio>
        </div>
      </div>
    </div><div class="question-cards">${questionCard()}</div>
    <div class="training-actions"><button type="button" data-action="add-question">Add another question</button>
      <button class="primary" type="submit">Save questions</button>
      <button type="button" data-action="reset-question">Clear form and start over</button></div>
      <p class="question-save-status" role="status" aria-live="polite"></p></form>`, "form-block") +
      block("Find question by ID", `<div class="training-grid">${field("Question ID", input("lookup_id", 'type="number" min="1"'))}</div>
        <div class="training-actions"><button type="button" data-action="lookup">Find question</button></div>`) +
      block("Find passage by ID", `<div class="training-grid">${field("Passage ID", input("passage_lookup_id", 'type="number" min="1"'))}</div>
        <div class="training-actions"><button type="button" data-action="passage-lookup">Find passage and linked questions</button></div>`) + listBlock;

  panels.dialogues.innerHTML = block("Generate dialogue segments", `<form class="dialogue-form"><div class="training-grid">
    ${field("Filter section", select("filter_section", ["All", "Listening", "Language Form and Meaning", "Reading"]))}
    ${field("Filter exam point", '<select name="filter_exam_point"><option value="">All</option></select>')}
    ${field("Source question", '<select name="question_id" required></select>', true)}
    ${field("DeepSeek provider", input("provider", 'value="DeepSeek" required'))}
    ${field("Model (optional override)", input("model"))}
    ${field("Number of segments in this session", input("count", 'type="number" min="1" max="50" value="1" required'))}
    ${field("L1 policy", select("l1_policy", ["Chinese scaffolding allowed", "English only"]))}
    ${field("Learner English name (optional)", input("learner_name"))}
    ${field("Scenario (optional)", input("scenario"))}
    ${field("Mastery change after a correct completed item", input("mastery_change_on_correct", 'type="number" min="-1" max="1" step="0.01" value="0.1" required'))}
    ${field("Learner errors for selected exam point — one per line", area("learner_errors"), true)}
    ${field("Complete mastery roster as JSON: component names mapped to 0", area("mastery", 'required placeholder=\'{"component": 0}\' '), true)}
    <label class="training-field full check-field"><span><input name="roster_confirmed" type="checkbox" required> I confirmed whether the roster contains 42 components or 42 components plus three question types.</span></label>
    ${field("Segment weights (JSON)", area("segment_weights"), true)}
    ${field("Reason weights (JSON)", area("reason_weights"), true)}
    ${field("Affective weights (JSON)", area("affect_weights"), true)}
    ${field("Code-mixing weights (JSON)", area("code_mixing_weights"), true)}
    ${field("History length weights (JSON)", area("history_weights"), true)}
    <p class="full">The first segment is opening. Answer requirement, warm-up and history constraints are derived.</p>
    </div><div class="training-actions"><button type="button" data-action="question">View selected question</button>
    <button type="button" data-action="roster">Use knowledge list as zeroed roster</button>
    <button class="primary" type="submit">Generate</button></div></form>`, "form-block") + listBlock;

  panels.references.innerHTML = block("Generate reference responses", `<form class="reference-form"><div class="training-grid">
    ${field("GLM provider", input("provider", 'value="GLM" required'))}
    ${field("Model (optional override)", input("model"))}
    </div><p>Select dialogue records below. Existing responses are replaced only after a successful call.</p>
    <div class="training-actions"><button class="primary" type="submit">Generate selected</button></div></form>`, "form-block") +
    block("Available dialogues", '<div class="dialogue-source training-list"></div>') + listBlock;

  panels.base.innerHTML = block("Create base entry", `<form class="base-form"><div class="training-grid">
    ${field("Reference response", '<select name="reference_response_id" required></select>', true)}
    ${field("Sample ID", input("sample_id", "required"))}
    ${field("Exam ID", input("exam_id", "required"))}
    ${field("Split", input("split", 'value="train" required'))}
    ${field("Score band", input("score_band", 'placeholder="650-700 / A2-B1" required'))}
    ${field("Age", input("age_band", 'type="number" min="9" max="12" value="11" required'))}
    ${field("Correct rationale", area("correct_rationale", "required"), true)}
    ${field("Distractor rationale", area("distractor_rationale", "required"), true)}
    ${field("Gold moves (JSON array, exact codebook names)", area("gold_moves", 'placeholder=\'["Hint"]\' required'), true)}
    <p class="full">Move codebook: Verification, Correct Response, Topic Contingent, Response-Contingent, Bugs, Error Flagging, Hint, Guided revision / Cue, Try Again, Clarification Check, Prompt, Backchannel, Affective / Social Feedback, Exam Point Explanation, Option Elimination, Strategy Tip, L1 Support.</p>
    ${field("Last student move type", select("move_type", ["Q", "A", "S", "F", "O"]))}
    ${field("Move status", select("move_status", ["N", "A", "P"]))}
    ${field("Context tag", select("context_tag", ["n/a", "Listening", "Language Form and Meaning", "Reading"]))}
    ${field("Teacher taxonomy labels (JSON array)", area("teacher_taxonomy_labels", 'placeholder=\'["Hint"]\' required'), true)}
    </div><div class="training-actions"><button type="button" data-action="preview-base">Preview</button>
    <button class="primary" type="submit">Save base entry</button></div></form>`, "form-block") + listBlock;

  for (const kind of ["lora", "grpo"]) {
    panels[kind].innerHTML = block(`Create ${kind.toUpperCase()} records`, `
      <p>Select one or more base entries. Preview requires exactly one selection.</p>
      <div class="training-actions"><button type="button" data-action="preview">Preview selected</button>
      <button class="primary" type="button" data-action="generate">Generate selected</button></div>`, "form-block") +
      block("Available base entries", '<div class="base-source training-list"></div>') + listBlock;
  }

  const dialogueForm = panels.dialogues.querySelector("form");
  const questionForm = panels.questions.querySelector("form");
  const defaults = {
    segment_weights: {opening: 1, knowledge: 1, item: 1, post_item: 1, chat: 1},
    reason_weights: {A: 1, B: 1, C: 1, D: 1, E: 1, F: 1},
    affect_weights: {none: 0.7, shares_feeling: 0.15, anxious: 0.15},
    code_mixing_weights: {EN: 1, MIXED: 1, ZH: 1},
    history_weights: {"4": 1, "8": 1, "10": 1, "12": 1},
  };
  for (const [key, value] of Object.entries(defaults)) dialogueForm.elements[key].value = JSON.stringify(value);

  async function api(path, options = {}) {
    const response = await fetch(`/api/training${path}`, options);
    const data = await response.json();
    if (!response.ok) {
      let detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
      if (path === "/questions/batch" && Array.isArray(data.detail)) {
        detail = data.detail.map(error => {
          const location = error.loc ?? [];
          const questionIndex = location.indexOf("questions");
          const number = questionIndex >= 0 ? location[questionIndex + 1] : null;
          const prefix = Number.isInteger(number) ? `Question ${number + 1}: ` : "";
          return `${prefix}${error.msg}`;
        }).join("\n");
      }
      throw new Error(detail);
    }
    return data;
  }
  const jsonOptions = (method, body) => ({
    method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const previewDialog = document.getElementById("training-preview-dialog");
  const previewContent = document.getElementById("training-preview-content");
  previewDialog.querySelector('[data-action="close-preview"]').addEventListener("click", () => previewDialog.close());
  function showPreview(data, title = "Preview / details") {
    document.getElementById("training-preview-title").textContent = title;
    previewContent.textContent = JSON.stringify(data, null, 2);
    if (!previewDialog.open) previewDialog.showModal();
  }
  async function run(panel, action) {
    if (panel.dataset.busy === "true") return;
    panel.dataset.busy = "true";
    panel.setAttribute("aria-busy", "true");
    const buttons = [...panel.querySelectorAll("button")];
    const disabledStates = new Map(buttons.map(button => [button, button.disabled]));
    buttons.forEach(button => { button.disabled = true; });
    try {
      await action();
    } catch (error) {
      window.showGlobalError(error.message);
    } finally {
      panel.dataset.busy = "false";
      panel.removeAttribute("aria-busy");
      panel.querySelectorAll("button").forEach(button => {
        button.disabled = disabledStates.get(button) ?? false;
      });
    }
  }
  const parse = (form, name) => {
    try { return JSON.parse(form.elements[name].value); }
    catch { throw new Error(`${name}: enter valid JSON.`); }
  };
  function setOptions(element, rows, value, label) {
    const previous = element.value;
    element.replaceChildren();
    for (const row of rows) {
      const option = document.createElement("option");
      option.value = value(row);
      option.textContent = label(row);
      element.append(option);
    }
    if ([...element.options].some(option => option.value === previous)) element.value = previous;
  }
  function makeButton(text, handler, disabled = false) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = text;
    button.disabled = disabled;
    button.addEventListener("click", handler);
    return button;
  }
  const KNOWLEDGE_PAGE_SIZE = 10;
  const knowledgeColumns = ["id", "type", "category", "name", "description", "mark", "difficulty"];
  let knowledgePage = 0;
  function renderKnowledgeTable(container, rows) {
    container.replaceChildren();
    if (!rows.length) {
      knowledgePage = 0;
      container.textContent = "No records yet.";
      return;
    }

    const orderedRows = [...rows].sort((left, right) => Number(left.id) - Number(right.id));
    const pageCount = Math.ceil(orderedRows.length / KNOWLEDGE_PAGE_SIZE);
    knowledgePage = Math.min(knowledgePage, pageCount - 1);
    const table = document.createElement("table");
    table.className = "knowledge-table";
    table.setAttribute("aria-label", "Saved knowledge points");
    const header = table.createTHead().insertRow();
    for (const column of knowledgeColumns) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = column;
      header.append(cell);
    }
    const body = table.createTBody();
    const start = knowledgePage * KNOWLEDGE_PAGE_SIZE;
    for (const row of orderedRows.slice(start, start + KNOWLEDGE_PAGE_SIZE)) {
      const tableRow = body.insertRow();
      for (const column of knowledgeColumns) {
        const cell = tableRow.insertCell();
        const value = row[column];
        cell.textContent = value == null ? "" : String(value);
      }
    }
    const tableWrap = document.createElement("div");
    tableWrap.className = "knowledge-table-wrap";
    tableWrap.append(table);
    container.append(tableWrap);

    if (pageCount > 1) {
      const busy = container.closest(".train-data-content")?.dataset.busy === "true";
      const pagination = document.createElement("div");
      pagination.className = "knowledge-pagination";
      pagination.append(makeButton("Previous page", () => {
        knowledgePage -= 1;
        renderKnowledgeTable(container, orderedRows);
      }, busy || knowledgePage === 0));
      const status = document.createElement("span");
      status.className = "knowledge-page-status";
      status.textContent = `Page ${knowledgePage + 1} of ${pageCount} · ${orderedRows.length} records`;
      pagination.append(status);
      pagination.append(makeButton("Next page", () => {
        knowledgePage += 1;
        renderKnowledgeTable(container, orderedRows);
      }, busy || knowledgePage >= pageCount - 1));
      container.append(pagination);
    }
  }
  function renderRows(container, rows, describe, inspect, remove, selectable = false, extra = null, related = null) {
    container.replaceChildren();
    if (!rows.length) {
      container.textContent = "No records yet.";
      return;
    }
    for (const row of rows) {
      const wrapper = document.createElement("div");
      wrapper.className = "training-row";
      const disabled = container.closest(".train-data-content")?.dataset.busy === "true";
      if (selectable) {
        const check = document.createElement("input");
        check.type = "checkbox";
        check.value = row.id ?? row.sample_id;
        check.setAttribute("aria-label", `Select ${check.value}`);
        wrapper.append(check);
      }
      const summary = document.createElement("span");
      summary.className = "training-summary";
      summary.textContent = describe(row);
      wrapper.append(summary);
      if (inspect) wrapper.append(makeButton("View", () => inspect(row), disabled));
      if (related && related.when(row)) {
        wrapper.append(makeButton(related.label, () => related.inspect(row), disabled));
      }
      if (extra) wrapper.append(makeButton("Download JSON", () => extra(row), disabled));
      if (remove) wrapper.append(makeButton("Delete", () => remove(row), disabled));
      container.append(wrapper);
    }
  }
  const selected = container => [...container.querySelectorAll('input[type="checkbox"]:checked')].map(x => x.value);
  async function removeRecord(panel, path, refresh) {
    if (!window.confirm("Delete this record?")) return;
    await run(panel, async () => {
      await api(path, {method: "DELETE"});
      await refreshAll();
    });
  }

  let questions = [], questionTypes = [], passages = [], knowledge = [], dialogues = [], references = [], bases = [];
  const questionCards = questionForm.querySelector(".question-cards");
  const passageAudioInput = questionForm.elements.passage_audio;
  const passageAudioArea = questionForm.querySelector(".passage-audio");
  const existingAudio = passageAudioArea.querySelector(".passage-audio-existing");
  const localAudio = passageAudioArea.querySelector(".passage-audio-preview");
  const maxPassageAudioBytes = 50 * 1024 * 1024;
  const passageAudioTypes = new Set([
    "audio/mpeg", "audio/wav", "audio/x-wav", "audio/wave", "audio/ogg",
    "audio/webm", "audio/mp4", "audio/x-m4a", "audio/flac", "audio/x-flac",
  ]);
  const passageAudioExtensions = {
    mp3: "audio/mpeg", wav: "audio/wav", ogg: "audio/ogg", webm: "audio/webm",
    mp4: "audio/mp4", m4a: "audio/x-m4a", flac: "audio/flac",
  };
  let passageAudioUrl = null;
  let passageAudioRevision = 0;
  function passageAudioType(file) {
    return file.type.toLowerCase() || passageAudioExtensions[file.name.split(".").pop().toLowerCase()] || "";
  }
  function passageAudioError(file) {
    if (!file) return "";
    if (!file.size) return "Audio must not be empty.";
    if (file.size > maxPassageAudioBytes) return "Audio must be no larger than 50 MiB.";
    if (!passageAudioTypes.has(passageAudioType(file))) return "Choose a supported audio format.";
    return "";
  }
  function clearPassageAudio() {
    passageAudioInput.value = "";
    passageAudioInput.setCustomValidity("");
    if (passageAudioUrl) URL.revokeObjectURL(passageAudioUrl);
    passageAudioUrl = null;
    localAudio.hidden = true;
    localAudio.querySelector("audio").removeAttribute("src");
  }
  function readPassageAudio(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onerror = () => reject(new Error("Could not read the selected audio file."));
      reader.onabort = () => reject(new Error("Reading the selected audio file was cancelled."));
      reader.onload = () => resolve({
        filename: file.name,
        content_type: passageAudioType(file),
        data: String(reader.result).split(",", 2)[1],
      });
      reader.readAsDataURL(file);
    });
  }
  const cards = () => [...questionCards.querySelectorAll(".question-card")];
  const cardField = (card, name) => card.querySelector(`[name="${name}"]`);
  const knowledgeOrder = new WeakMap();
  function updateKnowledgeSelection(card) {
    const element = cardField(card, "knowledge_ids");
    const selected = [...element.selectedOptions].map(option => option.value);
    const previous = knowledgeOrder.get(card) ?? [];
    const ordered = previous.filter(value => selected.includes(value));
    for (const value of selected) {
      if (!ordered.includes(value)) ordered.push(value);
    }
    knowledgeOrder.set(card, ordered);
    const primary = [...element.options].find(option => option.value === ordered[0]);
    card.querySelector(".knowledge-selection-status").textContent = primary
      ? `Primary: ${primary.textContent}. First selected is primary; deselect it to change.`
      : "Select one or more points. The first selected is primary; use Ctrl to select multiple.";
    return ordered;
  }
  function updateQuestionCardLabels() {
    const allCards = cards();
    allCards.forEach((card, index) => {
      card.querySelector("legend").textContent = `Question ${index + 1}`;
      card.querySelector('[data-action="remove-question"]').hidden = allCards.length === 1;
    });
  }
  function updateQuestionKnowledgeOptions(card) {
    const element = cardField(card, "knowledge_ids");
    const selectedValues = new Set([...element.selectedOptions].map(option => option.value));
    setOptions(element, knowledge, x => x.id, x => `${x.id}: ${x.name}`);
    for (const option of element.options) option.selected = selectedValues.has(option.value);
    updateKnowledgeSelection(card);
  }
  function updateQuestionTypeOptions(section, resetSelection = false) {
    const types = questionTypes.filter(row => row.section === section);
    for (const card of cards()) {
      const typeSelect = cardField(card, "question_type");
      if (resetSelection) typeSelect.value = "";
      setOptions(typeSelect, types, row => row.type, row => row.type);
      typeSelect.disabled = types.length === 0;
    }
  }
  function updatePassageField(preserveText = false) {
    const passageId = questionForm.elements.passage_id.value;
    const creating = passageId === "new";
    const grammar = questionForm.elements.section.value === "Language Form and Meaning";
    const passageInput = questionForm.elements.passage;
    const difficultyInput = questionForm.elements.passage_difficulty;
    const contextInput = questionForm.elements.passage_context;
    const selectedPassage = passages.find(row => String(row.id) === passageId);
    const passageField = passageInput.closest(".training-field");
    const visible = creating || Boolean(selectedPassage);
    const listening = questionForm.elements.section.value === "Listening" && visible;
    const hasAudio = listening && (Boolean(selectedPassage?.has_audio) || passageAudioInput.files.length > 0);
    passageField.hidden = !visible;
    passageInput.disabled = !visible;
    passageInput.required = visible && !hasAudio && !grammar;
    for (const metadataInput of [difficultyInput, contextInput]) {
      metadataInput.disabled = !visible;
      metadataInput.closest(".training-field").hidden = !visible;
    }
    passageField.querySelector("span").textContent = selectedPassage
      ? "Shared passage text (changes apply to linked questions)"
      : grammar ? "Passage text (optional)" : "Passage text";
    if (!preserveText) {
      passageInput.value = selectedPassage?.content ?? "";
      difficultyInput.value = selectedPassage?.difficulty ?? "";
      contextInput.value = selectedPassage?.context ?? "";
    }
    passageAudioArea.hidden = !listening;
    passageAudioInput.disabled = !listening;
    passageAudioArea.querySelector(".passage-audio-warning").textContent = selectedPassage && !grammar
      ? "This passage is shared among questions. Replacing its audio affects every linked question; leave the file empty to keep the existing audio."
      : "Add a transcript, audio, or both.";
    existingAudio.hidden = !(listening && selectedPassage?.has_audio);
    const player = existingAudio.querySelector("audio");
    if (!existingAudio.hidden) {
      const src = `/api/training/passages/${encodeURIComponent(selectedPassage.id)}/audio?v=${passageAudioRevision}`;
      if (player.getAttribute("src") !== src) player.setAttribute("src", src);
      existingAudio.querySelector(".passage-audio-name").textContent =
        `Existing audio: ${selectedPassage.audio_filename || "Audio"}${selectedPassage.audio_mime_type ? ` (${selectedPassage.audio_mime_type})` : ""}`;
    } else {
      player.removeAttribute("src");
    }
  }
  function updatePassageOptions(section, resetSelection = false, preserveText = false) {
    const passageSelect = questionForm.elements.passage_id;
    const previous = passageSelect.value;
    if (resetSelection) passageSelect.value = "";
    const options = [
      {id: "", label: "No passage"},
      {id: "new", label: "Create new passage"},
      ...passages.filter(row => row.section === section).map(row => ({
        id: String(row.id),
        label: `Passage ${row.id} · ${row.amount ?? 0} question(s)${row.context ? ` · ${row.context}` : ""}${row.difficulty ? ` · difficulty ${row.difficulty}` : ""} · ${(row.content || row.audio_filename || "Empty passage").replace(/\s+/g, " ").slice(0, 100)}`,
      })),
    ];
    setOptions(passageSelect, options, row => row.id, row => row.label);
    if (passageSelect.value !== previous) clearPassageAudio();
    updatePassageField(preserveText && passageSelect.value === previous);
  }
  function filterQuestions() {
    const section = dialogueForm.elements.filter_section.value;
    const point = dialogueForm.elements.filter_exam_point.value;
    const filtered = questions.filter(x => x.verified && (section === "All" || x.section === section) && (!point || x.exam_point === point));
    setOptions(dialogueForm.elements.question_id, filtered, x => x.id, x => `${x.id}: ${x.section} — ${x.question}`);
  }
  async function refreshAll() {
    [questions, questionTypes, passages, knowledge, dialogues, references, bases] = await Promise.all([
      api("/questions"), api("/question-types"), api("/passages"), api("/knowledge"),
      api("/dialogues"), api("/references"), api("/base-entries"),
    ]);
    const sectionSelect = questionForm.elements.section;
    setOptions(
      sectionSelect,
      [...new Set(questionTypes.map(row => row.section))],
      section => section,
      section => section,
    );
    updateQuestionTypeOptions(sectionSelect.value);
    updatePassageOptions(sectionSelect.value, false, true);
    for (const card of cards()) updateQuestionKnowledgeOptions(card);
    updateQuestionCardLabels();
    renderKnowledgeTable(panels.knowledgeItems.querySelector(".saved-records"), knowledge);
    const filter = dialogueForm.elements.filter_exam_point;
    setOptions(filter, [{name: ""}, ...[...new Set(questions.map(x => x.exam_point))].sort().map(name => ({name}))],
      x => x.name, x => x.name || "All");
    filterQuestions();
    setOptions(panels.base.querySelector("form").elements.reference_response_id, references,
      x => x.id, x => `${x.id}: dialogue ${x.synthesis_prompt_id}${x.sample_id ? ` — ${x.sample_id}` : ""}`);
    renderRows(panels.questions.querySelector(".saved-records"), [...questions].sort((a, b) => a.id - b.id),
      x => `${x.id} · ${x.section} · ${x.question_type}${x.verified ? "" : " · unreviewed"}${x.passage_id == null ? "" : ` · passage ${x.passage_id}`} · ${x.question}`,
      x => run(panels.questions, async () => {
        if (cards().length > 1 && !window.confirm("Discard the unsaved questions and edit this question?")) return;
        const data = await api(`/questions/${x.id}`);
        clearPassageAudio();
        cards().slice(1).forEach(card => card.remove());
        updateQuestionCardLabels();
        const card = cards()[0];
        questionForm.elements.section.value = data.section;
        updateQuestionTypeOptions(data.section);
        updatePassageOptions(data.section);
        questionForm.elements.passage_id.value = data.passage_id == null ? "" : String(data.passage_id);
        updatePassageField();
        for (const [key, value] of Object.entries(data)) {
          const element = cardField(card, key);
          if (element && key !== "additional_knowledge_ids") {
            element.value = value ?? "";
          }
        }
        const selectedKnowledge = [data.knowledge_point_id, ...data.additional_knowledge_ids].map(String);
        for (const option of cardField(card, "knowledge_ids").options) {
          option.selected = selectedKnowledge.includes(option.value);
        }
        knowledgeOrder.set(card, selectedKnowledge);
        updateKnowledgeSelection(card);
        questionForm.dataset.editId = x.id;
        questionForm.querySelector('[data-action="add-question"]').hidden = true;
        cardField(card, "verified").checked = false;
        showPreview(data, "Question details");
      }),
      x => removeRecord(panels.questions, `/questions/${x.id}`),
      false, null,
      {
        when: x => x.passage_id != null,
        label: "View passage",
        inspect: x => run(panels.questions, async () => {
          const passage = await api(`/passages/${x.passage_id}`);
          showPreview(passage, `Passage ${passage.id} and linked questions`);
        }),
      });
    renderRows(panels.dialogues.querySelector(".saved-records"), dialogues,
      x => `${x.id} · question ${x.question_id} · ${x.segment_type} · ${x.dialogue ? "dialogue available" : "no dialogue"}`,
      x => showPreview(x), x => removeRecord(panels.dialogues, `/dialogues/${x.id}`));
    renderRows(panels.references.querySelector(".dialogue-source"), dialogues,
      x => `${x.id} · question ${x.question_id} · ${x.segment_type} · ${x.reference_id ? "reference exists" : "no reference"}`,
      x => showPreview(x), null, true);
    renderRows(panels.references.querySelector(".saved-records"), references,
      x => `${x.id} · dialogue ${x.synthesis_prompt_id} · ${x.model}`,
      x => showPreview(x), x => removeRecord(panels.references, `/references/${x.id}`));
    renderRows(panels.base.querySelector(".saved-records"), bases,
      x => `${x.sample_id} · ${x.split} · reference ${x.reference_response_id}`,
      x => showPreview(x), x => removeRecord(panels.base, `/base-entries/${encodeURIComponent(x.sample_id)}`));
    for (const kind of ["lora", "grpo"]) {
      const panel = panels[kind];
      renderRows(panel.querySelector(".base-source"), bases, x => `${x.sample_id} · ${x.split}`,
        x => showPreview(x), null, true);
      const records = await api(`/${kind}/records`);
      renderRows(panel.querySelector(".saved-records"), records,
        x => `${x.id} · ${x.sample_id} · ${x.split}`, x => {
          const payload = kind === "lora" ? {messages: JSON.parse(x.messages)} :
            {prompt: JSON.parse(x.prompt), hidden: JSON.parse(x.hidden)};
          showPreview(payload);
        }, x => removeRecord(panel, `/${kind}/records/${x.id}`), false, x => {
          const payload = kind === "lora" ? {messages: JSON.parse(x.messages)} :
            {prompt: JSON.parse(x.prompt), hidden: JSON.parse(x.hidden)};
          const url = URL.createObjectURL(new Blob([JSON.stringify(payload, null, 2)], {type: "application/json"}));
          const link = document.createElement("a");
          link.href = url;
          link.download = `${kind}-${x.id}.json`;
          link.click();
          window.setTimeout(() => URL.revokeObjectURL(url), 1000);
        });
    }
  }

  const ocrButton = panels.ocr.querySelector('[data-action="ocr"]');
  const ocrStatus = panels.ocr.querySelector(".ocr-status");
  ocrButton.addEventListener("click", async () => {
    const imageInput = panels.ocr.querySelector('[name="image"]');
    const file = imageInput.files[0];
    if (!file) {
      ocrStatus.textContent = "Choose a photograph first.";
      return;
    }
    const buttonLabel = ocrButton.textContent;
    ocrButton.disabled = true;
    ocrButton.textContent = "Recognizing...";
    imageInput.disabled = true;
    ocrStatus.textContent = "Recognizing with the local Qwen3-VL model; please wait.";
    const started = Date.now();
    const timer = window.setInterval(() => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      ocrStatus.textContent = `Recognizing locally… ${seconds}s. Please wait.`;
    }, 1000);
    try {
      const data = new FormData();
      data.append("image", file);
      const result = await api("/ocr", {method: "POST", body: data});
      panels.ocr.querySelector('[name="ocr_text"]').value = result.text;
      ocrStatus.textContent = result.truncated
        ? "Recognition reached its output limit. Some text may be missing; review the photograph."
        : result.text
        ? "Recognition complete. Review the text and answer manually."
        : "No text was recognized. Try a clearer image.";
    } catch (error) {
      ocrStatus.textContent = "";
      window.showGlobalError(error.message);
    } finally {
      window.clearInterval(timer);
      ocrButton.disabled = false;
      ocrButton.textContent = buttonLabel;
      imageInput.disabled = false;
    }
  });
  let photographUrl = null;
  panels.ocr.querySelector('[name="image"]').addEventListener("change", event => {
    if (photographUrl) URL.revokeObjectURL(photographUrl);
    const image = panels.ocr.querySelector(".training-image");
    const file = event.target.files[0];
    photographUrl = file ? URL.createObjectURL(file) : null;
    image.hidden = !photographUrl;
    if (photographUrl) image.src = photographUrl;
    else image.removeAttribute("src");
  });
  window.addEventListener("pagehide", () => {
    if (photographUrl) URL.revokeObjectURL(photographUrl);
    if (passageAudioUrl) URL.revokeObjectURL(passageAudioUrl);
  });
  panels.questions.querySelector('[data-action="lookup"]').addEventListener("click", () => run(panels.questions, async () => {
    const id = panels.questions.querySelector('[name="lookup_id"]').value;
    if (!/^[1-9]\d*$/.test(id)) throw new Error("Enter a valid question ID.");
    showPreview(await api(`/questions/${id}`), "Question details");
  }));
  panels.questions.querySelector('[data-action="passage-lookup"]').addEventListener("click", () => run(panels.questions, async () => {
    const id = panels.questions.querySelector('[name="passage_lookup_id"]').value;
    if (!/^[1-9]\d*$/.test(id)) throw new Error("Enter a valid passage ID.");
    const passage = await api(`/passages/${id}`);
    showPreview(passage, `Passage ${passage.id} and linked questions`);
  }));
  const analysisForm = panels.analysis.querySelector(".analysis-form");
  const analysisResult = analysisForm.querySelector(".analysis-result");
  for (const name of ["section", "question"]) {
    analysisForm.elements[name].addEventListener("input", () => analysisResult.replaceChildren());
  }
  analysisForm.addEventListener("submit", event => {
    event.preventDefault();
    const section = analysisForm.elements.section.value;
    const question = analysisForm.elements.question.value;
    analysisResult.textContent = "Analyzing with the local model...";
    run(panels.analysis, async () => {
      let data;
      try {
        data = await api("/question-analysis", jsonOptions("POST", {section, question}));
      } catch (error) {
        analysisResult.replaceChildren();
        throw error;
      }
      if (section !== analysisForm.elements.section.value || question !== analysisForm.elements.question.value) {
        analysisResult.textContent = "The input changed during analysis. Please analyze it again.";
        return;
      }
      const type = document.createElement("p");
      type.textContent = `Question type: ${data.question_type.type} (ID ${data.question_type.id})`;
      const points = document.createElement("p");
      points.textContent = data.knowledge_points.length
        ? `Knowledge points: ${data.knowledge_points.map(point => `${point.name} (ID ${point.id})`).join(", ")}`
        : "Knowledge points: none clearly identified.";
      const answer = document.createElement("p");
      answer.textContent = data.correct_answer === null
        ? "Correct answer: cannot be determined from the provided information."
        : `Correct answer: ${data.correct_answer}`;
      analysisResult.replaceChildren(type, points, answer);
    });
  });
  const knowledgeForm = panels.knowledgeItems.querySelector("form");
  knowledgeForm.addEventListener("submit", event => {
    event.preventDefault();
    run(panels.knowledgeItems, async () => {
      const data = Object.fromEntries(new FormData(knowledgeForm));
      data.mark = data.mark || null;
      data.difficulty = data.difficulty === "" ? null : Number(data.difficulty);
      await api("/knowledge", jsonOptions("POST", data));
      knowledgeForm.reset();
      await refreshAll();
    });
  });
  panels.questions.querySelector('[data-action="reset-question"]').addEventListener("click", () => {
    if (cards().length > 1 && !window.confirm("Discard the unsaved questions?")) return;
    questionForm.reset();
    clearPassageAudio();
    cards().slice(1).forEach(card => card.remove());
    delete questionForm.dataset.editId;
    questionForm.querySelector('[data-action="add-question"]').hidden = false;
    questionForm.querySelector(".question-save-status").textContent = "";
    knowledgeOrder.delete(cards()[0]);
    updateKnowledgeSelection(cards()[0]);
    updateQuestionCardLabels();
    updateQuestionTypeOptions(questionForm.elements.section.value);
    updatePassageOptions(questionForm.elements.section.value, true);
  });
  questionForm.querySelector('[data-action="add-question"]').addEventListener("click", () => {
    questionCards.insertAdjacentHTML("beforeend", questionCard());
    updateQuestionTypeOptions(questionForm.elements.section.value);
    updateQuestionKnowledgeOptions(cards().at(-1));
    updateQuestionCardLabels();
  });
  questionCards.addEventListener("click", event => {
    const button = event.target.closest('[data-action="remove-question"]');
    if (!button || cards().length === 1) return;
    if (!window.confirm("Remove this unsaved question?")) return;
    button.closest(".question-card").remove();
    updateQuestionCardLabels();
  });
  questionCards.addEventListener("change", event => {
    if (event.target.matches('select[name="knowledge_ids"]')) {
      updateKnowledgeSelection(event.target.closest(".question-card"));
    }
  });
  questionForm.elements.section.addEventListener("change", () => {
    clearPassageAudio();
    updateQuestionTypeOptions(questionForm.elements.section.value, true);
    updatePassageOptions(questionForm.elements.section.value, true);
  });
  questionForm.elements.passage_id.addEventListener("change", () => {
    clearPassageAudio();
    updatePassageField();
  });
  passageAudioInput.addEventListener("change", () => {
    if (passageAudioUrl) URL.revokeObjectURL(passageAudioUrl);
    passageAudioUrl = null;
    const file = passageAudioInput.files[0];
    const error = passageAudioError(file);
    passageAudioInput.setCustomValidity(error);
    if (file && !error) passageAudioUrl = URL.createObjectURL(file);
    localAudio.hidden = !passageAudioUrl;
    const player = localAudio.querySelector("audio");
    if (passageAudioUrl) player.src = passageAudioUrl;
    else player.removeAttribute("src");
    updatePassageField(true);
    if (!passageAudioInput.validity.valid) passageAudioInput.reportValidity();
  });
  questionForm.addEventListener("submit", event => {
    event.preventDefault();
    run(panels.questions, async () => {
      const form = event.currentTarget;
      form.querySelector(".question-save-status").textContent = "";
      const selectedPassage = form.elements.passage_id.value;
      const currentPassage = passages.find(row => String(row.id) === selectedPassage);
      const passageText = form.elements.passage.value;
      const data = {
        section: form.elements.section.value,
        passage_id: selectedPassage && selectedPassage !== "new" ? Number(selectedPassage) : null,
        passage: !selectedPassage || (currentPassage && passageText === (currentPassage.content ?? ""))
          ? null : passageText,
        difficulty: form.elements.passage_difficulty.value
          ? Number(form.elements.passage_difficulty.value) : null,
        context: form.elements.passage_context.value || null,
      };
      const audioFile = passageAudioInput.files[0];
      const audioError = passageAudioError(audioFile);
      if (audioError) throw new Error(audioError);
      if (selectedPassage && data.section !== "Language Form and Meaning" && !passageText.trim() &&
          !(data.section === "Listening" && (audioFile || currentPassage?.has_audio))) {
        throw new Error("Enter passage text or select listening audio.");
      }
      const questionData = cards().map(card => {
        const item = {};
        for (const name of ["question_type", "question", "option_a", "option_b", "option_c",
          "option_d", "correct_answer", "explanation"]) {
          item[name] = cardField(card, name).value;
        }
        const selectedKnowledge = updateKnowledgeSelection(card).map(Number);
        item.knowledge_point_id = selectedKnowledge[0];
        item.additional_knowledge_ids = selectedKnowledge.slice(1);
        item.verified = cardField(card, "verified").checked;
        return item;
      });
      const editId = form.dataset.editId;
      if (audioFile) data.passage_audio = await readPassageAudio(audioFile);
      const saved = editId
        ? [await api(`/questions/${editId}`, jsonOptions("PUT", {...data, ...questionData[0]}))]
        : await api("/questions/batch", jsonOptions("POST", {...data, questions: questionData}));
      const selectedSection = data.section;
      form.reset();
      clearPassageAudio();
      if (audioFile) passageAudioRevision += 1;
      cards().slice(1).forEach(card => card.remove());
      knowledgeOrder.delete(cards()[0]);
      delete form.dataset.editId;
      form.querySelector('[data-action="add-question"]').hidden = false;
      form.querySelector(".question-save-status").textContent =
        `Saved question IDs: ${saved.map(question => question.id).join(", ")}.`;
      updateQuestionCardLabels();
      await refreshAll();
      form.elements.section.value = selectedSection;
      updateQuestionTypeOptions(form.elements.section.value);
      updatePassageOptions(selectedSection, true);
      if (saved[0].passage_id != null) {
        form.elements.passage_id.value = String(saved[0].passage_id);
      }
      updatePassageField();
    });
  });
  panels.dialogues.querySelector('[data-action="roster"]').addEventListener("click", () => run(panels.dialogues, async () => {
    const names = knowledge.map(x => x.name);
    if (new Set(names).size !== names.length) throw new Error("Knowledge names must be unique for a mastery roster.");
    dialogueForm.elements.mastery.value = JSON.stringify(Object.fromEntries(names.map(name => [name, 0])), null, 2);
  }));
  for (const name of ["filter_section", "filter_exam_point"]) {
    dialogueForm.elements[name].addEventListener("change", filterQuestions);
  }
  panels.dialogues.querySelector('[data-action="question"]').addEventListener("click", () => run(panels.dialogues, async () => {
    const id = dialogueForm.elements.question_id.value;
    if (!id) throw new Error("Select a question first.");
    showPreview(await api(`/questions/${id}`), "Question details");
  }));
  dialogueForm.addEventListener("submit", event => {
    event.preventDefault();
    run(panels.dialogues, async () => {
      const data = Object.fromEntries(new FormData(dialogueForm));
      data.question_id = Number(data.question_id);
      data.count = Number(data.count);
      data.mastery_change_on_correct = Number(data.mastery_change_on_correct);
      data.roster_confirmed = dialogueForm.elements.roster_confirmed.checked;
      data.learner_errors = data.learner_errors.split("\n").map(x => x.trim()).filter(Boolean);
      delete data.filter_section;
      delete data.filter_exam_point;
      for (const key of ["mastery", ...Object.keys(defaults)]) data[key] = parse(dialogueForm, key);
      const result = await api("/dialogues/generate", jsonOptions("POST", data));
      await refreshAll();
      showPreview(result, "Dialogue generation result");
    });
  });
  panels.references.querySelector("form").addEventListener("submit", event => {
    event.preventDefault();
    run(panels.references, async () => {
      const data = Object.fromEntries(new FormData(event.target));
      data.dialogue_ids = selected(panels.references.querySelector(".dialogue-source")).map(Number);
      if (!data.dialogue_ids.length) throw new Error("Select at least one dialogue.");
      const result = await api("/references/generate", jsonOptions("POST", data));
      await refreshAll();
      showPreview(result, "Reference generation result");
    });
  });
  function baseData(form) {
    const data = Object.fromEntries(new FormData(form));
    data.reference_response_id = Number(data.reference_response_id);
    data.age_band = Number(data.age_band);
    data.gold_moves = parse(form, "gold_moves");
    data.teacher_taxonomy_labels = parse(form, "teacher_taxonomy_labels");
    data.last_student_move = {move_type: data.move_type, move_status: data.move_status, context_tag: data.context_tag};
    delete data.move_type;
    delete data.move_status;
    delete data.context_tag;
    return data;
  }
  const baseForm = panels.base.querySelector("form");
  panels.base.querySelector('[data-action="preview-base"]').addEventListener("click", () => run(panels.base, async () => {
    if (!baseForm.reportValidity()) return;
    showPreview(await api("/base-entries/preview", jsonOptions("POST", baseData(baseForm))), "Base entry preview");
  }));
  baseForm.addEventListener("submit", event => {
    event.preventDefault();
    run(panels.base, async () => {
      await api("/base-entries", jsonOptions("POST", baseData(baseForm)));
      await refreshAll();
    });
  });
  for (const kind of ["lora", "grpo"]) {
    const panel = panels[kind];
    panel.querySelector('[data-action="preview"]').addEventListener("click", () => run(panel, async () => {
      const ids = selected(panel.querySelector(".base-source"));
      if (ids.length !== 1) throw new Error("Select exactly one base entry to preview.");
      showPreview(await api(`/${kind}/preview/${encodeURIComponent(ids[0])}`), `${kind.toUpperCase()} preview`);
    }));
    panel.querySelector('[data-action="generate"]').addEventListener("click", () => run(panel, async () => {
      const sample_ids = selected(panel.querySelector(".base-source"));
      if (!sample_ids.length) throw new Error("Select at least one base entry.");
      const result = await api(`/${kind}/generate`, jsonOptions("POST", {sample_ids}));
      await refreshAll();
      showPreview(result, `${kind.toUpperCase()} generation result`);
    }));
  }
  document.querySelectorAll(".train-data-tab, #train-data-tab").forEach(button => {
    button.addEventListener("click", () => run(panels.questions, async () => {
      await refreshAll();
    }));
  });
})();
