(() => {
  const panels = {
    knowledgeItems: document.getElementById("knowledge-point-panel"),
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

  panels.knowledgeItems.innerHTML = block("Add knowledge point", `<form class="knowledge-form"><div class="training-grid">
    ${field("Type", select("knowledge_type", ["knowledge", "strategy"]))}
    ${field("Category", input("category", 'required placeholder="Grammar, Vocabulary, Reading detail, etc."'))}
    ${field("Name", input("knowledge_name", "required"))}
    ${field("Description", area("description", 'rows="4"'), true)}
    ${field("Mark", area("mark", 'rows="4"'), true)}
    ${field("Difficulty", input("difficulty", 'type="number" step="1"'))}
    </div><div class="training-actions"><button class="primary" type="submit">Save knowledge point</button></div></form>`, "form-block") +
    block("Saved knowledge points", '<div class="training-list saved-records"></div>');

  panels.questions.innerHTML = block("Local OCR", `
    <div class="training-grid">
      ${field("Photograph", input("image", 'type="file" accept="image/png,image/jpeg,image/webp,image/bmp"'))}
      <img class="training-image" alt="Selected question photograph" hidden style="max-width:100%;max-height:300px">
      ${field("Recognized text — review and copy into the fields below", area("ocr_text"), true)}
    </div><div class="training-actions"><button type="button" data-action="ocr">Recognize locally</button>
      <span class="ocr-status" role="status" aria-live="polite"></span></div>`) +
    block("Review and save question", `<form class="question-form"><div class="training-grid">
      ${field("Section", select("section", ["Listening", "Language Form and Meaning", "Reading"]))}
      ${field("Question type", input("question_type", "required"))}
      ${field("Passage", area("passage"), true)}
      ${field("Question", area("question", "required"), true)}
      ${["a", "b", "c", "d"].map(letter => field(`Option ${letter.toUpperCase()}`, input(`option_${letter}`, "required"))).join("")}
      ${field("Correct answer", select("correct_answer", ["A", "B", "C", "D"]))}
      ${field("Primary knowledge point", '<select name="knowledge_point_id" required></select>')}
      ${field("Additional knowledge points", '<select name="additional_knowledge_ids" multiple></select>')}
      ${field("Explanation", area("explanation", "required"), true)}
      <label class="training-field full check-field"><span><input name="verified" type="checkbox" required> I reviewed the question, answer and explanation.</span></label>
    </div><div class="training-actions"><button class="primary" type="submit">Save question</button>
      <button type="button" data-action="reset-question">New question</button></div></form>`, "form-block") +
      block("Find question by ID", `<div class="training-grid">${field("Question ID", input("lookup_id", 'type="number" min="1"'))}</div>
        <div class="training-actions"><button type="button" data-action="lookup">Find question</button></div>`) + listBlock;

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
      const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || data);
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
  function renderRows(container, rows, describe, inspect, remove, selectable = false, extra = null) {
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

  let questions = [], knowledge = [], dialogues = [], references = [], bases = [];
  function filterQuestions() {
    const section = dialogueForm.elements.filter_section.value;
    const point = dialogueForm.elements.filter_exam_point.value;
    const filtered = questions.filter(x => (section === "All" || x.section === section) && (!point || x.exam_point === point));
    setOptions(dialogueForm.elements.question_id, filtered, x => x.id, x => `${x.id}: ${x.section} — ${x.question}`);
  }
  async function refreshAll() {
    [questions, knowledge, dialogues, references, bases] = await Promise.all([
      api("/questions"), api("/knowledge"), api("/dialogues"), api("/references"), api("/base-entries"),
    ]);
    const questionForm = panels.questions.querySelector("form");
    for (const name of ["knowledge_point_id", "additional_knowledge_ids"]) {
      setOptions(questionForm.elements[name], knowledge, x => x.id, x => `${x.id}: ${x.name}`);
    }
    renderKnowledgeTable(panels.knowledgeItems.querySelector(".saved-records"), knowledge);
    const filter = dialogueForm.elements.filter_exam_point;
    setOptions(filter, [{name: ""}, ...[...new Set(questions.map(x => x.exam_point))].sort().map(name => ({name}))],
      x => x.name, x => x.name || "All");
    filterQuestions();
    setOptions(panels.base.querySelector("form").elements.reference_response_id, references,
      x => x.id, x => `${x.id}: dialogue ${x.synthesis_prompt_id}${x.sample_id ? ` — ${x.sample_id}` : ""}`);
    renderRows(panels.questions.querySelector(".saved-records"), questions,
      x => `${x.id} · ${x.section} · ${x.question}`,
      x => run(panels.questions, async () => {
        const data = await api(`/questions/${x.id}`);
        for (const [key, value] of Object.entries(data)) {
          if (questionForm.elements[key] && key !== "additional_knowledge_ids") questionForm.elements[key].value = value ?? "";
        }
        for (const option of questionForm.elements.additional_knowledge_ids.options) {
          option.selected = data.additional_knowledge_ids.includes(Number(option.value));
        }
        questionForm.dataset.editId = x.id;
        questionForm.elements.verified.checked = false;
        showPreview(data, "Question details");
      }),
      x => removeRecord(panels.questions, `/questions/${x.id}`));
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

  const ocrButton = panels.questions.querySelector('[data-action="ocr"]');
  const ocrStatus = panels.questions.querySelector(".ocr-status");
  ocrButton.addEventListener("click", async () => {
    const imageInput = panels.questions.querySelector('[name="image"]');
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
      panels.questions.querySelector('[name="ocr_text"]').value = result.text;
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
  panels.questions.querySelector('[name="image"]').addEventListener("change", event => {
    if (photographUrl) URL.revokeObjectURL(photographUrl);
    const image = panels.questions.querySelector(".training-image");
    const file = event.target.files[0];
    photographUrl = file ? URL.createObjectURL(file) : null;
    image.hidden = !photographUrl;
    if (photographUrl) image.src = photographUrl;
    else image.removeAttribute("src");
  });
  window.addEventListener("pagehide", () => {
    if (photographUrl) URL.revokeObjectURL(photographUrl);
  });
  panels.questions.querySelector('[data-action="lookup"]').addEventListener("click", () => run(panels.questions, async () => {
    const id = panels.questions.querySelector('[name="lookup_id"]').value;
    if (!/^[1-9]\d*$/.test(id)) throw new Error("Enter a valid question ID.");
    showPreview(await api(`/questions/${id}`), "Question details");
  }));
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
    const form = panels.questions.querySelector("form");
    form.reset();
    delete form.dataset.editId;
  });
  panels.questions.querySelector("form").addEventListener("submit", event => {
    event.preventDefault();
    run(panels.questions, async () => {
      const form = event.target;
      const data = Object.fromEntries(new FormData(form));
      data.knowledge_point_id = Number(data.knowledge_point_id);
      data.additional_knowledge_ids = [...form.elements.additional_knowledge_ids.selectedOptions].map(x => Number(x.value));
      data.verified = form.elements.verified.checked;
      const editId = form.dataset.editId;
      await api(editId ? `/questions/${editId}` : "/questions", jsonOptions(editId ? "PUT" : "POST", data));
      form.reset();
      delete form.dataset.editId;
      await refreshAll();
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
