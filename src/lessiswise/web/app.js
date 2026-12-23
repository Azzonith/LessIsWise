"use strict";
const input = document.getElementById("input");
const output = document.getElementById("output");
const cleanButton = document.getElementById("clean");
const loadSampleButton = document.getElementById("load-sample");
const clearInputButton = document.getElementById("clear-input");
const copyOutputButton = document.getElementById("copy-output");
const buttonLabel = document.getElementById("button-label");
const kpiStrip = document.getElementById("kpi-strip");
const kpiReduction = document.getElementById("kpi-reduction");
const kpiReductionBar = document.getElementById("kpi-reduction-bar");
const kpiChars = document.getElementById("kpi-chars");
const kpiBudget = document.getElementById("kpi-budget");
const kpiLatency = document.getElementById("kpi-latency");
const kpiWindows = document.getElementById("kpi-windows");
const kpiTokens = document.getElementById("kpi-tokens");
const kpiRequests = document.getElementById("kpi-requests");
const SAMPLE_SUPPORT_EMAIL = `Subject: URGENT – Server Connection Issues and Random Freezing

Hello dear Support Team at Avantage,

I hope everyone is doing well and having a wonderful week!

I'm writing because we've been experiencing a really frustrating technical problem lately. I've been working at this company for almost 6 years now, and I've never experienced anything quite like this before. We recently moved our office to a new building, and honestly, the coffee machine here is much better than at the old location, although the parking situation is terrible.

Anyway, getting back to the issue.

Every day at approximately 02:30 AM, our main Windows Server 2022 machine freezes for about 15–20 minutes, and the Veeam Backup & Replication (VBR) service loses its connection to the backup repository. Backup jobs fail with the message "Repository connection lost." Sometimes we have to restart the entire server manually to restore functionality.

This has been happening for the past 9 days. We tried restarting the VBR services and updating Windows, but nothing has helped so far.

Our IT manager, Robert, suggested that it might be related to the network switch, but I'm not convinced. We also purchased new office chairs last month, which shouldn't have anything to do with this, but I thought I'd mention it just in case.

By the way, my daughter recently started university in Prague, and I've been helping her move into her apartment, so it's been a really stressful month for me.

My personal information:

- Full Name: Michael Anderson
- Date of Birth: 14 March 1987
- Phone: +1 (555) 014-8293
- Personal Email: michael.anderson@example.com
- Work Email: michael.anderson@northbridge.example.com
- Home Address: 2458 Oakwood Avenue, Springfield, IL 62704
- Employee ID: EMP-58219
- Department: IT Infrastructure

Technical environment:

- Server: SRV-BACKUP-03
- Operating System: Windows Server 2022
- VBR Version: 12.1
- Server IP: 192.168.10.45
- Backup Repository: NAS-BACKUP-02
- Last failure: 02:34 AM

Please help us resolve this issue as soon as possible because our management is getting increasingly concerned about unsuccessful backups.

Also, if someone could recommend a good wireless keyboard, that would be fantastic. Mine has been acting strangely lately.

Thank you very much for your assistance, and I hope you have a fantastic day!

Best regards,
Michael Anderson
Senior IT Administrator

Confidentiality Notice: This email and its contents are intended only for the designated recipient. If you received this message by mistake, please delete it immediately and notify the sender. Please consider the environment before printing this email.`;
const statusText = document.getElementById("status");
const modelState = document.getElementById("model-state");
const modelPicker = document.getElementById("model");
const providerNotice = document.getElementById("provider-notice");
const boilerplateSwitch = document.getElementById("remove-boilerplate");
const contactSwitch = document.getElementById("remove-contact-details");
const thoroughSwitch = document.getElementById("thorough");
const goalInput = document.getElementById("goal");
const goalModeNote = document.getElementById("goal-mode-note");
const presetChips = Array.from(document.querySelectorAll(".preset-chip"));
const maxTokensInput = document.getElementById("max-output-tokens");
const minKeepSlider = document.getElementById("min-keep-probability");
const passageThreshold = document.getElementById("passage-threshold");
const work = document.getElementById("work");
const metrics = document.getElementById("metrics");
const inspection = document.getElementById("inspection");
const decisions = document.getElementById("decisions");
const diffToggleControl = document.getElementById("diff-toggle-control");
const diffToggle = document.getElementById("show-passage-diff");
const passageDiff = document.getElementById("passage-diff");
const passageDiffText = document.getElementById("passage-diff-text");
let busy = false;
let modelsReady = false;
let remoteReady = false;
let modelCheck = 0;
let passageDiffAvailable = false;
let inputCharacterLimit = null;
let inputTooLong = false;

function updateControls() {
  const hasGoal = Boolean(goalInput.value.trim());
  boilerplateSwitch.disabled = busy || hasGoal;
  contactSwitch.disabled = busy || hasGoal;
  goalModeNote.hidden = !hasGoal;
  thoroughSwitch.disabled = busy;
  goalInput.disabled = busy;
  maxTokensInput.disabled = busy;
  minKeepSlider.disabled = busy || !maxTokensInput.value.trim();
  presetChips.forEach(chip => {
    chip.disabled = busy;
    chip.classList.toggle("active", Boolean(chip.dataset.goal) && chip.dataset.goal === goalInput.value.trim());
  });
}

function isRemoteModel() {
  return modelPicker.selectedOptions[0]?.dataset.remote === "true";
}

function remoteProviderName() {
  const selected = modelPicker.value;
  if (selected === "perplexity") return "Perplexity";
  if (selected === "openai") return "OpenAI";
  return "Remote provider";
}

function characterCount(value) { return Array.from(value).length.toLocaleString(); }
function refreshCounts() {
  const inputLength = Array.from(input.value).length;
  inputTooLong = inputCharacterLimit !== null && inputLength > inputCharacterLimit;
  const maximum = inputCharacterLimit === null ? "" : ` / ${inputCharacterLimit.toLocaleString()}`;
  document.getElementById("input-count").textContent = `${inputLength.toLocaleString()}${maximum} characters`;
  const limitNotice = document.getElementById("input-limit");
  limitNotice.hidden = !inputTooLong;
  limitNotice.textContent = inputTooLong ? "This text exceeds the editor limit. The full input is here. Use a shorter section to clean it." : "";
  input.setAttribute("aria-invalid", String(inputTooLong));
  const showingDiff = passageDiffAvailable && diffToggle.checked;
  document.getElementById("output-count").textContent = `${showingDiff ? "Cleaned: " : ""}${characterCount(output.value)} characters`;
  clearInputButton.hidden = !input.value;
  copyOutputButton.hidden = !output.value;
  cleanButton.disabled = busy || !modelsReady || (isRemoteModel() && !remoteReady) || inputTooLong || !input.value.trim();
}
function showResultView() {
  const showingDiff = passageDiffAvailable && diffToggle.checked;
  output.hidden = showingDiff;
  passageDiff.hidden = !showingDiff;
  document.getElementById("result-title").textContent = showingDiff ? "Changes" : "Cleaned text";
  refreshCounts();
}
function clearPassageDiff() {
  passageDiffAvailable = false;
  diffToggleControl.hidden = true;
  passageDiffText.replaceChildren();
  showResultView();
}
function renderRemovalDiff(data, source) {
  clearPassageDiff();
  if (data.status === "skipped" || !Array.isArray(data.source_map)) return;
  // Source-map offsets are Unicode code points, not JavaScript UTF-16 indices.
  const characters = Array.from(source);
  let position = 0;
  let removedCharacters = 0;
  function appendRemoved(end) {
    if (end <= position) return;
    const removed = document.createElement("del");
    removed.className = "passage-removed";
    removed.title = "Removed from the cleaned text";
    removed.textContent = characters.slice(position, end).join("");
    passageDiffText.append(removed);
    removedCharacters += end - position;
    position = end;
  }
  data.source_map.forEach(entry => {
    if (entry.source === null) return;
    appendRemoved(entry.source.start);
    passageDiffText.append(document.createTextNode(characters.slice(position, entry.source.end).join("")));
    position = entry.source.end;
  });
  appendRemoved(characters.length);
  document.getElementById("diff-summary").textContent = removedCharacters ? `${removedCharacters.toLocaleString()} characters removed · crossed out` : "Nothing removed";
  passageDiffAvailable = true;
  diffToggleControl.hidden = false;
  showResultView();
}
diffToggle.addEventListener("change", showResultView);
function message(text, error = false) {
  statusText.textContent = text;
  statusText.className = error ? "error" : "";
}
function describeBudget(bp) {
  const count = `${bp.achieved_tokens}/${bp.target_tokens}`;
  if (!bp.exact_counter) return `${count} est. tokens · ${bp.budget_met ? "estimated fit" : "over target"}`;
  return `${count} tokens · ${bp.budget_met ? "met" : "over target"}`;
}
function describeLimit({reason, maximum}) {
  const max = maximum.toLocaleString();
  const stageName = "Passage cleanup";
  if (reason === "passage_candidate_limit") {
    return `${stageName} exceeded the limit of ${max} passage candidates.`;
  }
  if (reason === "context_limit") return `The text and questions for ${stageName.toLowerCase()} exceeded the model's ${max}-token limit.`;
  return `${stageName} would exceed the budget of ${max} model calls for this run.`;
}
async function checkModel() {
  const selected = modelPicker.value;
  const check = ++modelCheck;
  const remote = isRemoteModel();
  const providerName = remoteProviderName();
  providerNotice.textContent = `${providerName} receives the full input when you click Clean text.`;
  providerNotice.hidden = !remote;
  remoteReady = false;
  if (remote) {
    updateControls();
    showThresholds();
  }
  refreshCounts();
  modelState.className = "model-state";
  modelState.lastElementChild.textContent = "Checking model…";
  try {
    const response = await fetch(`/api/status?model=${encodeURIComponent(selected)}`, {signal: AbortSignal.timeout(5000)});
    const data = await response.json();
    if (check !== modelCheck) return;
    remoteReady = remote && data.ready;
    modelState.className = `model-state ${data.ready ? "ready" : "offline"}`;
    modelState.lastElementChild.textContent = data.ready
      ? (remote ? `${providerName} key configured` : "Local model ready")
      : (data.error || "Local model offline");
    modelState.title = data.model || "";
    const budgetBasis = document.getElementById("budget-basis");
    budgetBasis.textContent = data.exact_counter ? "optional · exact" : "optional · estimated";
    budgetBasis.title = data.budget_counter || "Approximate count based on UTF-8 bytes";
    if (Number.isSafeInteger(data.limits?.input_characters)) {
      inputCharacterLimit = data.limits.input_characters;
    }
    const contextLimit = data.limits?.context_tokens;
    const context = Number.isSafeInteger(contextLimit) ? `${contextLimit.toLocaleString()}-token model context` : "model context";
    document.getElementById("input-help").textContent = `The editor accepts up to ${inputCharacterLimit?.toLocaleString()} characters. Each scoring window must fit in the ${context}.`;
    updateControls();
    refreshCounts();
  } catch {
    if (check !== modelCheck) return;
    modelState.className = "model-state offline";
    modelState.lastElementChild.textContent = "Model unavailable";
  }
}
async function loadModels() {
  try {
    const response = await fetch("/api/models", {signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error("Could not load models.");
    const data = await response.json();
    modelPicker.replaceChildren();
    data.models.forEach(model => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.label;
      if (model.remote) option.dataset.remote = "true";
      modelPicker.append(option);
    });
    modelPicker.value = data.default;
    showThresholds();
    modelsReady = true;
    modelPicker.disabled = data.models.length < 2;
    refreshCounts();
    checkModel();
  } catch (error) {
    message(error.message, true);
    modelState.lastElementChild.textContent = "Local UI unavailable";
  }
}
function renderDecisions(data, source) {
  const rows = data.decisions;
  const audit = data.passage_pruning;
  const selection = audit?.removal_rule === "complete_sentence_selection";
  const verified = audit?.removal_rule === "inline_verified_probability";
  const coverage = data.coverage;
  const sources = coverage?.selection;
  const showIntent = verified && !sources;
  document.getElementById("primary-score-label").hidden = selection;
  document.getElementById("secondary-score-label").hidden = selection;
  document.getElementById("context-score-label").hidden = !showIntent;
  document.getElementById("primary-score-label").textContent = "Removal score";
  document.getElementById("secondary-score-label").textContent = verified ? "Useful information" : "Keep score";
  document.getElementById("context-score-label").textContent = "Author request";
  const details = [];
  if (selection) {
    details.push("The model selected passages in one request. Mixed sentences stay whole.");
  } else {
    const cutoff = Math.round(data.thresholds.passage * 100);
    details.push(`Unified started with ${data.unit} scoring at a ${cutoff}% removal threshold.`);
    if (coverage?.stage1_windows) {
      details.push(`The first pass removed ${coverage.stage1_paragraphs_dropped} blocks.`);
    }
    if (sources?.refined) {
      details.push(`Unified checked sentences in ${sources.target_paragraph_ids.length} blocks to meet the target.`);
      if (sources.refinement_rollback_reason === "empty_selection") {
        details.push("Sentence cuts would have removed all selected text. Unified restored the blocks before fitting the budget.");
      }
    }
    if (sources?.rescued_source_ids.length) {
      const count = sources.rescued_source_ids.length;
      details.push(`The source minimum restored ${count} source${count === 1 ? "" : "s"}.`);
    }
    if (verified) details.push("Only proposed content removals receive extra checks.");
    if (coverage?.clause_parent) {
      details.push("Unified kept part of an oversized passage using its original score and a local punctuation boundary.");
    } else if (coverage?.budget_constraint === "fixed_content") {
      details.push("Required content alone exceeds the target.");
    } else if (coverage?.budget_constraint === "no_fitting_unit") {
      details.push("No complete passage or safe shorter extract fit the target. Unified kept the strongest passage.");
    } else if (coverage?.budget_rescue) {
      details.push("Unified kept a complete passage to avoid an empty result.");
    }
    if (data.budget_pruning) details.push(describeBudget(data.budget_pruning) + ".");
  }
  details.push("Check important facts against the original.");
  document.getElementById("decision-explanation").textContent = details.join(" ");
  const passageScores = document.getElementById("passage-scores");
  passageScores.replaceChildren();
  const passageRows = selection ? [] : audit?.role_passages || [];
  const characters = Array.from(source);
  passageScores.hidden = passageRows.length === 0;
  passageRows.forEach(row => {
    const card = document.createElement("div");
    card.className = "score-item" + (row.removed ? " score-removed" : "");
    const passage = document.createElement("p");
    passage.textContent = characters.slice(row.start, row.end).join("");
    const meta = document.createElement("div");
    meta.className = "score-meta";
    const badge = document.createElement("span");
    badge.className = "decision-pill " + (row.removed ? "pill-remove" : "pill-keep");
    badge.textContent = row.removed ? "Removed" : "Kept";
    meta.append(badge);
    if (row.probabilities && Object.keys(row.probabilities).length) {
      const keepScore = row.probabilities.keep;
      const dropScore = row.removal_probability;
      const makeProbBar = (label, value, fillClass) => {
        const bar = document.createElement("span");
        bar.className = "prob-bar";
        bar.append(document.createTextNode(`${label} ${(value * 100).toFixed(1)}% `));
        const track = document.createElement("span");
        track.className = "prob-track";
        const fill = document.createElement("span");
        fill.className = fillClass;
        fill.style.width = `${Math.max(0, Math.min(100, Math.round(value * 100)))}%`;
        track.append(fill);
        bar.append(track);
        return bar;
      };
      if (keepScore != null) meta.append(makeProbBar("Keep", keepScore, "prob-fill-keep"));
      if (dropScore != null) meta.append(makeProbBar("Drop", dropScore, "prob-fill-remove"));
      const details = [];
      if (row.stage) details.push(row.stage.replaceAll("_", " "));
      if (row.rescued) details.push("restored for source minimum");
      if (row.depends_on) details.push("linked to preceding context");
      if (row.inherited_from) details.push("score inherited from the whole passage");
      if (row.budget_removed) details.push("removed to fit the token budget");
      if (row.retention_reason) details.push(row.retention_reason.replaceAll("_", " "));
      if (row.information_probability != null) details.push(`useful info: ${(row.information_probability * 100).toFixed(1)}%`);
      if (row.author_intent_probability != null) details.push(`author request: ${(row.author_intent_probability * 100).toFixed(1)}%`);
      if (row.keep_probability != null) details.push(`keep score: ${(row.keep_probability * 100).toFixed(1)}%`);
      if (details.length) {
        const note = document.createElement("span");
        note.textContent = details.join(" · ");
        meta.append(note);
      }
    } else if (row.role) {
      const note = document.createElement("span");
      note.textContent = row.role.replaceAll("_", " ");
      meta.append(note);
    }
    card.append(passage, meta);
    passageScores.append(card);
  });
  decisions.replaceChildren();
  rows.forEach(row => {
    const tr = document.createElement("tr");
    const values = [row.passage, row.keep ? "Keep" : "Remove"];
    if (!selection) {
      const primary = row.scores.removable;
      const secondary = verified ? row.scores.information : row.scores.keep;
      values.push(
        primary == null ? "—" : `${(primary * 100).toFixed(1)}%`,
        secondary == null ? "—" : `${(secondary * 100).toFixed(1)}%`
      );
    }
    const extraScore = row.scores.author_request;
    if (showIntent) values.push(extraScore == null ? "—" : `${(extraScore * 100).toFixed(1)}%`);
    values.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (index === 1) td.className = row.keep ? "kept" : "removed";
      tr.append(td);
    });
    decisions.append(tr);
  });
  document.getElementById("decision-count").textContent = `(${rows.length} passages)`;
  inspection.hidden = rows.length === 0;
}
function clearResult() {
  output.value = "";
  clearPassageDiff();
  output.placeholder = "Your verbatim cleaned text will appear here.";
  metrics.textContent = "";
  kpiStrip.hidden = true;
  inspection.hidden = true;
  work.hidden = true;
  message("Ready when you are.");
  refreshCounts();
}
input.addEventListener("input", clearResult);
clearInputButton.addEventListener("click", () => {
  input.value = "";
  clearResult();
  input.focus();
});
copyOutputButton.addEventListener("click", async () => {
  if (!output.value) return;
  try {
    await navigator.clipboard.writeText(output.value);
    copyOutputButton.textContent = "Copied!";
    setTimeout(() => { copyOutputButton.textContent = "Copy cleaned"; }, 1400);
  } catch {
    output.select();
  }
});
loadSampleButton.addEventListener("click", () => {
  input.value = SAMPLE_SUPPORT_EMAIL;
  const supportPreset = presetChips[0];
  if (supportPreset && !goalInput.value.trim()) {
    goalInput.value = supportPreset.dataset.goal || "";
  }
  updateControls();
  showThresholds();
  clearResult();
  input.focus();
  input.setSelectionRange(0, 0);
  input.scrollTop = 0;
});
[input, goalInput].forEach(el => el.addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !cleanButton.disabled) {
    event.preventDefault();
    cleanButton.click();
  }
}));
function scopeChanged() {
  clearResult();
}
boilerplateSwitch.addEventListener("change", scopeChanged);
contactSwitch.addEventListener("change", scopeChanged);
thoroughSwitch.addEventListener("change", () => { showThresholds(); clearResult(); });
function showThresholds() {
  document.getElementById("passage-threshold-value").textContent = `${passageThreshold.value}%`;
  document.getElementById("min-keep-value").textContent = `${minKeepSlider.value}%`;
  document.getElementById("passage-threshold-note").textContent = modelPicker.value === "openai" && !thoroughSwitch.checked && !goalInput.value.trim() && !maxTokensInput.value.trim()
    ? "At 55% (with no goal or token budget), OpenAI uses one Responses request. Setting a goal, budget, or custom threshold uses OpenAI Decisions."
    : "Lower removes more passages. Higher keeps more.";
}
[passageThreshold, minKeepSlider].forEach(control => control.addEventListener("input", () => { showThresholds(); clearResult(); }));
[goalInput, maxTokensInput].forEach(control => control.addEventListener("input", () => { updateControls(); showThresholds(); clearResult(); }));
presetChips.forEach(chip => chip.addEventListener("click", () => {
  goalInput.value = chip.dataset.goal || "";
  updateControls();
  showThresholds();
  clearResult();
}));
modelPicker.addEventListener("change", () => { showThresholds(); clearResult(); checkModel(); });
cleanButton.addEventListener("click", async () => {
  if (busy || inputTooLong || !input.value.trim()) return;
  busy = true;
  input.readOnly = true;
  modelPicker.disabled = true;
  boilerplateSwitch.disabled = true;
  contactSwitch.disabled = true;
  thoroughSwitch.disabled = true;
  goalInput.disabled = true;
  maxTokensInput.disabled = true;
  minKeepSlider.disabled = true;
  passageThreshold.disabled = true;
  cleanButton.setAttribute("aria-busy", "true");
  buttonLabel.textContent = "Cleaning…";
  output.value = "";
  clearPassageDiff();
  metrics.textContent = "";
  inspection.hidden = true;
  work.hidden = true;
  refreshCounts();
  message("Checking and cleaning your text…");
  try {
    const reqBody = {
      text: input.value,
      model: modelPicker.value,
      remove_boilerplate: boilerplateSwitch.checked,
      remove_contact_details: contactSwitch.checked,
      thorough: thoroughSwitch.checked,
      passage_threshold: Number(passageThreshold.value) / 100,
    };
    const goalValue = goalInput.value.trim();
    if (goalValue) reqBody.goal = goalValue;
    const budgetValue = maxTokensInput.value.trim();
    if (budgetValue || maxTokensInput.validity.badInput) {
      const parsedBudget = Number(budgetValue);
      if (!Number.isSafeInteger(parsedBudget) || parsedBudget < 1) {
        throw new Error("Target tokens must be a positive whole number.");
      }
      reqBody.max_output_tokens = parsedBudget;
      reqBody.min_keep_probability = Number(minKeepSlider.value) / 100;
    }
    const response = await fetch("/api/clean", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify(reqBody), signal: AbortSignal.timeout(190000)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || data.detail || "Cleaning failed.");
    output.value = data.text;
    renderRemovalDiff(data, input.value);
    output.placeholder = data.text ? "Your cleaned text will appear here." : "All text was removed under the selected policy.";
    const removed = data.decisions.filter(row => !row.keep).length;
    const limits = data.limit_notices || [];
    if (data.status === "skipped") {
      document.getElementById("result-title").textContent = "Original text";
      const summary = limits.length ? `No text was processed. ${describeLimit(limits[0])} Try a shorter section and keep related details together.` : "There were no passages to check. Your input is intact.";
      message(data.budget_pruning ? `${summary} ${describeBudget(data.budget_pruning)}.` : summary, limits.length > 0);
      return;
    } else if (limits.length) {
      message(limits.map(describeLimit).join(" "));
    } else if (data.coverage?.verification_skip_reason || data.coverage?.refinement_skip_reason) {
      const verification = data.coverage.verification_skip_reason;
      const reason = verification || data.coverage.refinement_skip_reason;
      message(`${verification ? "Verification" : "Sentence refinement"} skipped (${reason.replaceAll("_", " ")}). Review the partial result.`);
    } else if (data.budget_pruning && !data.budget_pruning.budget_met) {
      message(`${describeBudget(data.budget_pruning)}. No more eligible passages could be removed. Review protections and the safety floor.`);
    } else if (data.budget_pruning?.extra_spans_dropped > 0) {
      message(`Removed ${removed} of ${data.decisions.length} passages, including ${data.budget_pruning.extra_spans_dropped} for the token budget. ${describeBudget(data.budget_pruning)}.`);
    } else if (!data.text.trim()) {
      message("All assessed passages were removed. Check the original before using the result.");
      output.placeholder = "All text was removed under the selected policy.";
    } else if (!removed) {
      message("The model kept every passage. Open the decision inspector for details.");
    } else {
      message(`Removed ${removed} of ${data.decisions.length} passages. Review the result.`);
    }
    const covBadge = data.coverage && data.coverage.windows_total > 1 ? ` · ${data.coverage.windows_assessed}/${data.coverage.windows_total} windows` : "";
    const rag = data.coverage?.selection;
    const sourceBadge = rag ? ` · ${rag.retained_source_ids.length}/${rag.available_sources} sources · ${rag.refined ? "sentence refinement" : data.unit}` : "";
    const budgetBadge = data.budget_pruning ? ` · ${describeBudget(data.budget_pruning)}` : "";
    const redPct = Math.max(0, Math.min(100, data.stats.character_reduction * 100));
    metrics.textContent = `${redPct.toFixed(1)}% fewer characters · ${data.stats.elapsed_seconds.toFixed(2)}s${covBadge}${sourceBadge}${budgetBadge}`;
    kpiReduction.textContent = `${redPct.toFixed(1)}%`;
    kpiReductionBar.style.width = `${redPct.toFixed(1)}%`;
    kpiChars.textContent = `${data.stats.output_chars.toLocaleString()} / ${data.stats.input_chars.toLocaleString()}`;
    kpiBudget.textContent = data.budget_pruning
      ? describeBudget(data.budget_pruning)
      : `${data.source_map.length} verbatim slice${data.source_map.length === 1 ? "" : "s"}`;
    kpiLatency.textContent = `${data.stats.elapsed_seconds.toFixed(2)}s`;
    kpiWindows.textContent = data.coverage
      ? `${data.coverage.windows_assessed}/${data.coverage.windows_total} window${data.coverage.windows_total === 1 ? "" : "s"} · ${(data.unit || "sentence").replace("_", "-")}`
      : `${(data.unit || "sentence").replace("_", "-")}`;
    kpiTokens.textContent = data.work.model_input_tokens == null
      ? `${data.work.questions} scores`
      : `${data.work.model_input_tokens.toLocaleString()} tok`;
    kpiRequests.textContent = `${data.work.requests} request${data.work.requests === 1 ? "" : "s"} · ${data.work.questions} scores`;
    kpiStrip.hidden = false;
    renderDecisions(data, input.value);
    work.hidden = false;
    const outputUnit = isRemoteModel() ? " model output tokens" : " model prompts";
    const evaluations = data.work.model_evaluations == null ? (data.work.model_prompts == null ? "" : " · " + data.work.model_prompts + outputUnit) : " · " + data.work.model_evaluations + (data.work.model_evaluations === 1 ? " model evaluation" : " model evaluations") + " · " + data.work.decision_slots + " isolated questions";
    const questionUnit = data.passage_pruning?.removal_rule === "complete_sentence_selection" ? "passage and review decisions" : "decision scores";
    work.textContent = `${data.work.questions} ${questionUnit}${evaluations} · ${data.work.requests} request${data.work.requests === 1 ? "" : "s"}${data.work.model_input_tokens == null ? "" : " · " + data.work.model_input_tokens.toLocaleString() + " model input tokens"}. ${data.stats.output_tokens == null ? "No target tokenizer configured." : `${data.stats.output_tokens} output tokens using ${data.stats.token_basis}.`}`;
    checkModel();
  } catch (error) {
    message(error.name === "TimeoutError" ? "The request timed out. Your input is intact." : error.message, true);
  } finally {
    busy = false;
    input.readOnly = false;
    modelPicker.disabled = !modelsReady || modelPicker.options.length < 2;
    updateControls();
    passageThreshold.disabled = false;
    cleanButton.removeAttribute("aria-busy");
    buttonLabel.textContent = "Clean text";
    refreshCounts();
  }
});
refreshCounts();
showThresholds();
updateControls();
loadModels();
