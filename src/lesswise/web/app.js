"use strict";
const input = document.getElementById("input");
const output = document.getElementById("output");
const cleanButton = document.getElementById("clean");
const buttonLabel = document.getElementById("button-label");
const statusText = document.getElementById("status");
const modelState = document.getElementById("model-state");
const modelPicker = document.getElementById("model");
const modePicker = document.getElementById("mode");
const boilerplateSwitch = document.getElementById("remove-boilerplate");
const contactSwitch = document.getElementById("remove-contact-details");
const blockSwitch = document.getElementById("block-first");
const passageThreshold = document.getElementById("passage-threshold");
const wordThreshold = document.getElementById("word-threshold");
const wordMap = document.getElementById("word-map");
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
let passageDiffAvailable = false;
let blockSupported = false;

function updateBlockControl() {
  blockSwitch.disabled = busy || !blockSupported || modePicker.value === "sentences-fast";
}

function characterCount(value) { return Array.from(value).length.toLocaleString(); }
function refreshCounts() {
  document.getElementById("input-count").textContent = `${characterCount(input.value)} characters`;
  const showingDiff = passageDiffAvailable && diffToggle.checked;
  document.getElementById("output-count").textContent = `${showingDiff ? "Cleaned: " : ""}${characterCount(output.value)} characters`;
  cleanButton.disabled = busy || !modelsReady || !input.value.trim();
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
async function checkModel() {
  const selected = modelPicker.value;
  modelState.className = "model-state";
  modelState.lastElementChild.textContent = "Checking local model…";
  try {
    const response = await fetch(`/api/status?model=${encodeURIComponent(selected)}`, {signal: AbortSignal.timeout(5000)});
    const data = await response.json();
    if (selected !== modelPicker.value) return;
    modelState.className = `model-state ${data.ready ? "ready" : "offline"}`;
    modelState.lastElementChild.textContent = data.ready ? "Local model ready" : "Local model offline";
    modelState.title = data.model || "";
    document.getElementById("fast-passages-option").disabled = !data.supports_fast_passages;
    blockSupported = Boolean(data.supports_block_passages);
    if (!blockSupported) blockSwitch.checked = false;
    updateBlockControl();
    if (!data.supports_fast_passages && modePicker.value === "sentences-fast") {
      modePicker.value = "sentences";
      clearResult();
    }
  } catch {
    if (selected !== modelPicker.value) return;
    modelState.className = "model-state offline";
    modelState.lastElementChild.textContent = "Local model unavailable";
  }
}
async function loadModels() {
  try {
    const response = await fetch("/api/models", {signal: AbortSignal.timeout(5000)});
    if (!response.ok) throw new Error("Could not load local models.");
    const data = await response.json();
    modelPicker.replaceChildren();
    data.models.forEach(model => {
      const option = document.createElement("option");
      option.value = model.id;
      option.textContent = model.label;
      modelPicker.append(option);
    });
    modelPicker.value = data.default;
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
  const words = data.mode === "words";
  const scoped = data.remove_boilerplate || data.remove_contact_details;
  document.getElementById("context-score-label").hidden = words || !scoped;
  document.getElementById("primary-score-label").textContent = words ? "Meaning preserved" : data.remove_contact_details ? "Removable under policy" : scoped ? "Boilerplate" : "Removable";
  document.getElementById("secondary-score-label").textContent = words ? "Literal information loss" : scoped ? "Case-specific content" : "Information";
  const audit = data.word_pruning;
  const blockScoring = Boolean(audit?.block_pruning);
  const spanActions = audit?.removal_rule === "span_action_and_author_intent" || blockScoring;
  const keepScoring = audit?.removal_rule === "keep_score_and_confirmation";
  if (keepScoring && !words) {
    document.getElementById("primary-score-label").textContent = "Keep score";
    document.getElementById("secondary-score-label").textContent = "Keep check";
    document.getElementById("context-score-label").hidden = true;
  }
  if (spanActions && !words) {
    document.getElementById("primary-score-label").textContent = "Removal score";
    document.getElementById("secondary-score-label").textContent = "Useful information";
    document.getElementById("context-score-label").textContent = "Author request";
  } else document.getElementById("context-score-label").textContent = "Text-review context";
  if (words && audit?.candidate_readout === "word_function_roles-v1") {
    document.getElementById("primary-score-label").textContent = "Dispensable wording";
    document.getElementById("secondary-score-label").textContent = "Substantive content";
  }
  let explanation = words ? "Scores judge each word's deletion in context. Kept words are shaded by the model's information-loss score; removed words are crossed out. Phrase selection and combined-edit checks determine the final result. " : scoped ? "Every passage is evaluated. Removal under the enabled policies needs removable above 50%, case-specific content below 50%, and text-review context below 50%. " : "Every passage is evaluated. Removal needs removable above 50% and information below 50%. ";
  if (audit) explanation += `${audit.candidate_count} word/span candidates scored; ${audit.checks.length} combined-edit checks. ${audit.validation_limit_reached ? "Review limit reached: unchecked edits were kept. " : ""}`;
  if (audit?.stages) explanation = `${audit.stages.passages.count} sentences/lines classified first. ${audit.stages.words.candidate_count} word/span candidates then scored on ${audit.stages.words.input_chars} retained characters; ${audit.checks.length} combined-edit checks. Review material and uncertainty involving review material are protected from word edits. Uncertainty among non-review roles still allows checked word edits. Words in removed passages have no individual word score. ${audit.validation_limit_reached ? "Review limit reached: unchecked edits were kept. " : ""}`;
  if (audit?.stages && !words) explanation = `${audit.stages.passages.count} sentence/clause spans assessed. Word compression is disabled. Changed nonempty output receives the supplied-material review check. `;
  if (blockScoring) explanation = `${audit.block_pruning.block_count} paragraphs/list blocks indexed; ${audit.block_pruning.refined_blocks} mixed or uncertain blocks refined into ${audit.block_pruning.refinement_passages} smaller spans. Small blocks use ${audit.block_pruning.direct_passages} direct span decisions. ${words ? "Word scoring uses only the retained output. " : "Word compression is disabled. "}Changed nonempty output receives the supplied-material review check. `;
  if (audit?.removal_rule === "independent_policy_passes") explanation += `Boilerplate is judged first with its original four roles. Redundant contact details are judged separately on retained passages; removed boilerplate and protected review text are not reconsidered. Each policy requires its own winning removable role above ${(audit.role_threshold * 100).toFixed(0)}%. `;
  else if (audit?.removal_rule === "joint_action_probability") explanation += `All enabled cleanup policies are judged together. Probabilities of mutually exclusive roles that imply the same enabled removal action are added; they do not compete against each other at the removal threshold. Redundant contacts share the ancillary category; there is no separate contact phase. `;
  else if (blockScoring) explanation += `Useful blocks stay together. Mixed or uncertain blocks receive sentence/clause decisions. Whole-block removal needs a score above ${(audit.block_pruning.block_delete_threshold * 100).toFixed(0)}%, useful information below ${(audit.block_pruning.block_information_threshold * 100).toFixed(0)}%, and actual request below 50%. A veto sends the block to refinement. `;
  else if (spanActions) explanation += `Each selected span is classified as substantive, ancillary, or redundant contact information. Probabilities of enabled removal categories share one action score. Concrete-information and actual-request checks apply to that span only; a useful neighbouring clause does not protect its filler. Model questions share the document prefix but are isolated from one another. `;
  if (audit?.review_task_check) explanation += `A document review-intent question shares that evaluation. ${audit.review_task_check.protected_document ? "The source was kept intact because supplied wording may be requested for review. " : "No document-wide review protection was applied. "}`;
  if (audit?.stages) explanation += `Passage removal needs ${spanActions || keepScoring ? "the removal score" : audit.removal_rule === "joint_action_probability" ? "the combined probability of enabled removable roles" : "an enabled role to win"} above ${(audit.role_threshold * 100).toFixed(0)}%. `;
  if (spanActions) explanation += `A useful-information score of at least ${(audit.passage_information_threshold * 100).toFixed(0)}% or an actual-request score of at least 50% retains that same span. `;
  if (audit?.passage_execution === "role-then-candidate-guards-v1") explanation += "Roles are scored first. Only possible removals receive the separate information and request checks; unasked checks have no score. ";
  if (keepScoring) explanation += "A keep score assesses the effect of deleting each passage. Only possible deletions receive an independently phrased keep check; a check of 50% or higher retains the passage. Every substantive topic and request matters. These scores are experimental model judgments. ";
  const componentCount = audit?.role_stages?.reduce((total, stage) => total + (stage.component_count || 0), 0) || 0;
  if (componentCount) explanation += `${componentCount} clause-context checks can veto a whole-passage deletion. Every component must score incidental above the passage cutoff before its whole passage can be removed. They use enclosing sentences and the full message, and never authorize deletion themselves. `;
  if (words && audit?.skip_reason) explanation += `The word stage was skipped (${audit.skip_reason.replaceAll("_", " ")}); passage cleanup was retained and no word edits were applied. `;
  if (blockScoring && audit.block_pruning.refinement_skip_reason) explanation += `Some blocks were kept without refinement (${audit.block_pruning.refinement_skip_reason.replaceAll("_", " ")}). `;
  else if (!words) explanation = explanation.replaceAll("above 50%", `above ${(data.thresholds.passage * 100).toFixed(0)}%`);
  if (audit?.word_thresholds && words) explanation += `Word proposals need a deletion score above ${(audit.word_thresholds.delete * 100).toFixed(0)}% and content/review scores below ${(audit.word_thresholds.retain * 100).toFixed(0)}%. Their combined review needs preservation above that deletion cutoff and overall loss below the loss cutoff. Additional subject, value, constraint, and relation checks must each score loss below ${(audit.word_thresholds.review_loss * 100).toFixed(0)}%. `;
  if (words && audit?.candidate_readout === "word_function_roles-v1") explanation += "Word/pair proposals compete between dispensable wording, substantive content, and wording needed for review. Each proposal includes its exact local before/after excerpt. ";
  if (data.remove_boilerplate) explanation += spanActions ? "Sentence and clause decisions can remove ancillary material before optional word scoring. " : "Whole ancillary passages are judged by role. A word can carry literal meaning yet belong to a removable footer. ";
  if (data.remove_contact_details) explanation += "Redundant requester contact details have an opt-in passage policy. Contact details needed for the issue, action, or text review are substantive. " + (spanActions ? "Separately scored clauses can keep issue context while removing adjacent padding. " : words ? "Mixed passages stay for ordinary word scoring. " : "Mixed passages are kept whole. ");
  document.getElementById("decision-explanation").textContent = explanation + "Cutoffs are experimental; model judgments can be wrong.";
  const passageScores = document.getElementById("passage-scores");
  passageScores.replaceChildren();
  const passageRows = scoped && audit ? audit.role_passages || audit.candidates.filter(row => row.id.startsWith("p")) : [];
  passageScores.hidden = passageRows.length === 0;
  passageRows.forEach(row => {
    const passage = document.createElement("p");
    passage.textContent = Array.from(source).slice(row.start, row.end).join("");
    const scores = document.createElement("small");
    if (row.probabilities) {
      scores.textContent = `Role: ${row.role.replaceAll("_", " ")} · ${Object.entries(row.probabilities).map(([role, probability]) => `${role.replaceAll("_", " ")}: ${(probability * 100).toFixed(1)}%`).join(" · ")} · ${row.removed ? "Removed" : "Kept"}${words && row.word_editing ? " · Word pass: " + row.word_editing.replaceAll("_", " ") : ""}`;
      if (row.role_stage) scores.textContent += ` · Policy: ${row.role_stage}`;
      if (row.boilerplate_evaluation) scores.textContent += ` · Boilerplate decision retained this passage (${row.boilerplate_evaluation.role.replaceAll("_", " ")})`;
      if (row.removal_probability != null) scores.textContent += ` · Policy removal score: ${(row.removal_probability * 100).toFixed(1)}%`;
      if (row.retention_reason === "substantive_component") scores.textContent += " · Kept: a clause may carry substantive content or useful context";
      if (row.information_probability != null) scores.textContent += ` · Useful information: ${(row.information_probability * 100).toFixed(1)}% · Actual request: ${(row.author_intent_probability * 100).toFixed(1)}%`;
      if (row.keep_probability != null) scores.textContent += ` · Keep score: ${(row.keep_probability * 100).toFixed(1)}% · Keep check: ${row.keep_confirmation == null ? "not needed" : (row.keep_confirmation * 100).toFixed(1) + "%"}`;
    } else {
      scores.textContent = `Boilerplate: ${(row.preserved * 100).toFixed(1)}% · Case-specific content: ${(row.information_loss * 100).toFixed(1)}%${row.context_required == null ? "" : " · Text-review context: " + (row.context_required * 100).toFixed(1) + "%"} · ${row.applied ? "Removed" : "Kept"}`;
    }
    passageScores.append(passage, scores);
  });
  wordMap.replaceChildren();
  wordMap.hidden = !words;
  if (words) {
    // Python offsets count Unicode code points, not JavaScript UTF-16 units.
    const characters = Array.from(source);
    let position = 0;
    rows.forEach(row => {
      wordMap.append(document.createTextNode(characters.slice(position, row.start).join("")));
      const token = document.createElement("span");
      const loss = row.scores.information;
      token.className = "word-token " + (!row.keep ? "word-removed" : loss >= .75 ? "word-high" : loss >= .5 ? "word-medium" : "");
      token.textContent = characters.slice(row.start, row.end).join("");
      const scoreLabel = audit?.candidate_readout === "word_function_roles-v1" ? "substantive-content score" : "information loss if deleted";
      token.title = `${row.keep ? "Kept" : "Removed"} · ${scoreLabel}: ${loss == null ? "not scored" : (loss * 100).toFixed(1) + "%"}`;
      wordMap.append(token);
      position = row.end;
    });
    wordMap.append(document.createTextNode(characters.slice(position).join("")));
  }
  decisions.replaceChildren();
  rows.forEach(row => {
    const tr = document.createElement("tr");
    const values = [row.passage, row.keep ? "Keep" : "Remove",
      (keepScoring ? row.scores.keep_probability : row.scores.removable) == null ? "—" : `${((keepScoring ? row.scores.keep_probability : row.scores.removable) * 100).toFixed(1)}%`,
      (keepScoring ? row.scores.keep_confirmation : row.scores.information) == null ? "—" : `${((keepScoring ? row.scores.keep_confirmation : row.scores.information) * 100).toFixed(1)}%`];
    const extraScore = spanActions ? row.scores.author_request : row.scores.context_required;
    if (!words && scoped && !keepScoring) values.push(extraScore == null ? "—" : `${(extraScore * 100).toFixed(1)}%`);
    values.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = value;
      if (index === 1) td.className = row.keep ? "kept" : "removed";
      tr.append(td);
    });
    decisions.append(tr);
  });
  document.getElementById("decision-count").textContent = `(${rows.length} ${words ? "words" : "passages"})`;
  inspection.hidden = rows.length === 0;
}
function clearResult() {
  output.value = "";
  clearPassageDiff();
  output.placeholder = "Your cleaned text will appear here.";
  metrics.textContent = "";
  inspection.hidden = true;
  work.hidden = true;
  message("Ready when you are.");
  refreshCounts();
}
input.addEventListener("input", clearResult);
function scopeChanged() {
  modePicker.options[0].textContent = boilerplateSwitch.checked || contactSwitch.checked ? "Passages → words · experimental" : "Words/spans · experimental";
  clearResult();
}
boilerplateSwitch.addEventListener("change", scopeChanged);
contactSwitch.addEventListener("change", scopeChanged);
blockSwitch.addEventListener("change", clearResult);
function showThresholds() {
  document.getElementById("passage-threshold-value").textContent = `${passageThreshold.value}%`;
  document.getElementById("word-threshold-value").textContent = `${wordThreshold.value}%`;
  document.getElementById("word-threshold-note").textContent = Number(wordThreshold.value) === 100 ? "Keep all words. Passage cleanup still applies." : `Deletion above ${wordThreshold.value}%, content/review below ${100 - Number(wordThreshold.value)}%. Lower allows more edits.`;
  document.getElementById("word-threshold-control").hidden = modePicker.value !== "words";
}
[passageThreshold, wordThreshold].forEach(control => control.addEventListener("input", () => { showThresholds(); clearResult(); }));
modelPicker.addEventListener("change", () => { clearResult(); checkModel(); });
modePicker.addEventListener("change", () => {
  document.getElementById("workspace").classList.toggle("word-mode", modePicker.value === "words");
  document.getElementById("word-note").hidden = modePicker.value !== "words";
  showThresholds();
  updateBlockControl();
  clearResult();
});
cleanButton.addEventListener("click", async () => {
  if (busy || !input.value.trim()) return;
  busy = true;
  input.readOnly = true;
  modelPicker.disabled = true;
  modePicker.disabled = true;
  boilerplateSwitch.disabled = true;
  contactSwitch.disabled = true;
  blockSwitch.disabled = true;
  passageThreshold.disabled = true;
  wordThreshold.disabled = true;
  cleanButton.setAttribute("aria-busy", "true");
  buttonLabel.textContent = "Cleaning…";
  output.value = "";
  clearPassageDiff();
  metrics.textContent = "";
  inspection.hidden = true;
  work.hidden = true;
  refreshCounts();
  message("The model is evaluating your text…");
  try {
    const response = await fetch("/api/clean", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: input.value, model: modelPicker.value, mode: modePicker.value, remove_boilerplate: boilerplateSwitch.checked, remove_contact_details: contactSwitch.checked, block_first: blockSwitch.checked && modePicker.value !== "sentences-fast", passage_threshold: Number(passageThreshold.value) / 100, word_threshold: Number(wordThreshold.value) / 100}), signal: AbortSignal.timeout(190000)
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Cleaning failed.");
    output.value = data.text;
    renderRemovalDiff(data, input.value);
    output.placeholder = data.text ? "Your cleaned text will appear here." : "All text was removed under the selected policy.";
    const removed = data.decisions.filter(row => !row.keep).length;
    if (data.status === "skipped") {
      message(data.reason === "word_candidate_limit" ? "Word/span candidate limit reached. Try a shorter excerpt or choose Sentences." : `No text was processed (${data.reason.replaceAll("_", " ")}).`, true);
    } else if (!data.text && (data.remove_boilerplate || data.remove_contact_details) && (data.mode === "sentences" || data.word_pruning?.scope_removals?.length)) {
      message(data.remove_contact_details ? "All text was removed under the selected passage policies." : "All text was classified as routine boilerplate and removed.");
      output.placeholder = "All text was removed under the selected policy.";
    } else if (data.word_pruning?.final_material_check?.passed === false) {
      message("Proposed changes were rejected because material requested for review may be missing. The original was kept.");
    } else if (data.mode === "words" && data.word_pruning?.skip_reason) {
      message(`Passage cleanup completed. Word edits were skipped (${data.word_pruning.skip_reason.replaceAll("_", " ")}). Review the result.`);
    } else if (!removed) {
      message(`The model kept every ${data.mode === "words" ? "word" : "passage"}. Inspect the scores to see why.`);
    } else {
      message(`Removed ${removed} of ${data.decisions.length} ${data.mode === "words" ? "words" : "passages"}. Review the result.`);
    }
    metrics.textContent = `${(data.stats.character_reduction * 100).toFixed(1)}% fewer characters · ${data.stats.elapsed_seconds.toFixed(2)}s`;
    if (data.status !== "skipped") renderDecisions(data, input.value);
    work.hidden = false;
    const evaluations = data.work.model_evaluations == null ? (data.work.model_prompts == null ? "" : " · " + data.work.model_prompts + " model prompts") : " · " + data.work.model_evaluations + " native decode batches · " + data.work.decision_slots + " isolated questions";
    work.textContent = `${data.work.questions} decision scores${evaluations} · ${data.work.requests} requests${data.work.model_input_tokens == null ? "" : " · " + data.work.model_input_tokens.toLocaleString() + " model input tokens"}. Target-model tokens and monetary savings are not configured.`;
    checkModel();
  } catch (error) {
    message(error.name === "TimeoutError" ? "The request timed out. Your input is intact." : error.message, true);
  } finally {
    busy = false;
    input.readOnly = false;
    modelPicker.disabled = !modelsReady || modelPicker.options.length < 2;
    modePicker.disabled = false;
    boilerplateSwitch.disabled = false;
    contactSwitch.disabled = false;
    updateBlockControl();
    passageThreshold.disabled = false;
    wordThreshold.disabled = false;
    cleanButton.removeAttribute("aria-busy");
    buttonLabel.textContent = "Clean text";
    refreshCounts();
  }
});
refreshCounts();
showThresholds();
loadModels();
