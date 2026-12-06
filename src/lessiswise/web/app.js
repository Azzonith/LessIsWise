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
const modePicker = document.getElementById("mode");
const boilerplateSwitch = document.getElementById("remove-boilerplate");
const contactSwitch = document.getElementById("remove-contact-details");
const thoroughSwitch = document.getElementById("thorough");
const blockSwitch = document.getElementById("block-first");
const goalInput = document.getElementById("goal");
const goalModeNote = document.getElementById("goal-mode-note");
const presetChips = Array.from(document.querySelectorAll(".preset-chip"));
const granularityPicker = document.getElementById("granularity");
const maxTokensInput = document.getElementById("max-output-tokens");
const minKeepSlider = document.getElementById("min-keep-probability");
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
let remoteReady = false;
let modelCheck = 0;
let passageDiffAvailable = false;
let blockSupported = false;
let inputCharacterLimit = null;
let inputTooLong = false;

function updateBlockControl() {
  const hasGoal = Boolean(goalInput.value.trim());
  const hasGoalOrBudget = Boolean(hasGoal || maxTokensInput.value.trim());
  blockSwitch.disabled = busy || !blockSupported || hasGoalOrBudget;
  if (hasGoalOrBudget) blockSwitch.checked = false;
  boilerplateSwitch.disabled = busy || hasGoal;
  contactSwitch.disabled = busy || hasGoal;
  goalModeNote.hidden = !hasGoal;
  thoroughSwitch.disabled = busy || modePicker.value === "words" || blockSwitch.checked;
  goalInput.disabled = busy || modePicker.value === "words";
  granularityPicker.disabled = busy || modePicker.value === "words" || blockSwitch.checked;
  maxTokensInput.disabled = busy || modePicker.value === "words";
  minKeepSlider.disabled = busy || modePicker.value === "words" || !maxTokensInput.value.trim();
  presetChips.forEach(chip => {
    chip.disabled = busy || modePicker.value === "words";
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
function describeLimit({stage, reason, maximum}) {
  const max = maximum.toLocaleString();
  const stageName = {passages: "Passage cleanup", word_edits: "Word editing", block_refinement: "Checking smaller parts of blocks"}[stage];
  if (reason === "word_candidate_limit") {
    const candidates = stage === "word_edits" ? "word or pair edits" : "passage candidates (sentences, clauses, or blocks)";
    return `${stageName} exceeded the limit of ${max} ${candidates}.`;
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
    blockSupported = false;
    blockSwitch.checked = false;
    updateBlockControl();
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
    if (Number.isSafeInteger(data.limits?.input_characters)) {
      inputCharacterLimit = data.limits.input_characters;
    }
    const contextLimit = data.limits?.context_tokens;
    const context = Number.isSafeInteger(contextLimit) ? `${contextLimit.toLocaleString()}-token model context` : "model context";
    document.getElementById("input-help").textContent = remote
      ? `The counter shows the editor limit. The full input must fit in the selected ${providerName} mode.`
      : `The counter shows the editor limit. Each required check must fit in the ${context} alongside the full input.`;
    blockSupported = Boolean(data.supports_block_passages);
    if (!blockSupported) blockSwitch.checked = false;
    updateBlockControl();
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
  const words = data.mode === "words";
  const scoped = data.remove_boilerplate || data.remove_contact_details;
  const audit = data.word_pruning;
  const selection = audit?.removal_rule === "complete_sentence_selection";
  document.getElementById("primary-score-label").hidden = selection;
  document.getElementById("secondary-score-label").hidden = selection;
  document.getElementById("context-score-label").hidden = words || !scoped || selection;
  document.getElementById("primary-score-label").textContent = words ? "Meaning preserved" : data.remove_contact_details ? "Removable under policy" : scoped ? "Boilerplate" : "Removable";
  document.getElementById("secondary-score-label").textContent = words ? "Literal information loss" : scoped ? "Case-specific content" : "Information";
  const blockScoring = Boolean(audit?.block_pruning);
  const inlineScoring = audit?.removal_rule === "inline_probability" || audit?.removal_rule === "inline_verified_probability";
  const singlePass = audit?.removal_rule === "complete_sentence_actions" || audit?.removal_rule === "inline_probability";
  const spanActions = audit?.removal_rule === "span_action_and_author_intent" || blockScoring;
  const keepScoring = audit?.removal_rule === "keep_score_and_confirmation";
  if (keepScoring && !words) {
    document.getElementById("primary-score-label").textContent = "Keep score";
    document.getElementById("secondary-score-label").textContent = "Keep check";
    document.getElementById("context-score-label").hidden = true;
  }
  if (singlePass) {
    document.getElementById("primary-score-label").textContent = "Removal score";
    document.getElementById("secondary-score-label").textContent = inlineScoring ? "Keep score" : "Information";
    document.getElementById("context-score-label").hidden = true;
  }
  if (audit?.removal_rule === "inline_verified_probability") {
    document.getElementById("primary-score-label").textContent = "Removal score";
    document.getElementById("secondary-score-label").textContent = "Useful information";
    document.getElementById("context-score-label").textContent = "Author request";
    document.getElementById("context-score-label").hidden = false;
  } else if (spanActions && !words) {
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
  if (audit?.stages) {
    const ranking = audit.candidate_ranking ? `${audit.candidate_ranking.proposals} proposed word/span edits ranked. ` : "";
    explanation = `${audit.stages.passages.count} sentences/lines classified first. ${ranking}${audit.stages.words.candidate_count} word/span candidates fully scored on ${audit.stages.words.input_chars} retained characters. ${audit.checks.length} combined-edit checks. Review material and uncertainty involving review material are protected from word edits. Uncertainty among non-review roles still allows checked word edits. Words in removed passages have no individual word score. ${audit.validation_limit_reached ? "Review limit reached: unchecked edits were kept. " : ""}`;
  }
  if (audit?.stages && !words) explanation = `${audit.stages.passages.count} sentence/clause spans assessed. Word compression is disabled. Changed nonempty output receives the supplied-material review check. `;
  if (singlePass && !inlineScoring) explanation = `${audit.stages.passages.count} sentence/clause spans assessed in one scoring pass. A sentence is removed only if every span in it passes the removal threshold. `;
  if (inlineScoring) {
    const cov = data.coverage || audit?.coverage;
    const stageNote = cov && cov.stage1_windows ? ` (${cov.stage1_paragraphs_dropped} distractor paragraphs filtered in stage 1, ${cov.stage2_windows} sentence window${cov.stage2_windows === 1 ? "" : "s"} in stage 2)` : "";
    const winNote = cov && cov.windows_total > 1 ? ` across ${cov.windows_assessed}/${cov.windows_total} windows${stageNote}` : "";
    const bp = data.budget_pruning || audit?.budget_pruning;
    const budgetNote = bp ? ` Token budget target: ${bp.target_tokens} (${bp.achieved_tokens} achieved, ${bp.extra_spans_dropped} extra spans dropped, safety floor ${(bp.min_keep_probability * 100).toFixed(0)}%${bp.budget_met ? "" : " — safety floor preserved high-confidence facts"}).` : "";
    explanation = `Inline-marked (<sN>) Decider scoring evaluated ${rows.length} spans (${data.granularity || "sentence"})${winNote} with a ${(data.thresholds.passage * 100).toFixed(0)}% removal cutoff.${budgetNote} `;
  }
  if (blockScoring) explanation = `${audit.block_pruning.block_count} paragraphs/list blocks indexed; ${audit.block_pruning.refined_blocks} mixed or uncertain blocks refined into ${audit.block_pruning.refinement_passages} smaller spans. Small blocks use ${audit.block_pruning.direct_passages} direct span decisions. ${words ? "Word scoring uses only the retained output. " : "Word compression is disabled. "}Changed nonempty output receives the supplied-material review check. `;
  if (audit?.removal_rule === "independent_policy_passes") explanation += `Boilerplate is judged first with its original four roles. Redundant contact details are judged separately on retained passages; removed boilerplate and protected review text are not reconsidered. Each policy requires its own winning removable role above ${(audit.role_threshold * 100).toFixed(0)}%. `;
  else if (audit?.removal_rule === "joint_action_probability") explanation += `All enabled cleanup policies are judged together. Probabilities of mutually exclusive roles that imply the same enabled removal action are added; they do not compete against each other at the removal threshold. Redundant contacts share the ancillary category; there is no separate contact phase. `;
  else if (blockScoring) explanation += `Useful blocks stay together. Mixed or uncertain blocks receive sentence/clause decisions. Whole-block removal needs a score above ${(audit.block_pruning.block_delete_threshold * 100).toFixed(0)}%, useful information below ${(audit.block_pruning.block_information_threshold * 100).toFixed(0)}%, and actual request below 50%. A veto sends the block to refinement. `;
  else if (spanActions) explanation += `Each selected span is classified as substantive, ancillary, or redundant contact information. Probabilities of enabled removal categories share one action score. Concrete-information and actual-request checks apply to that span only; a useful neighbouring clause does not protect its filler. Questions share the document context within each scoring round. `;
  if (audit?.review_task_check) explanation += `A document review-intent question shares that evaluation. ${audit.review_task_check.protected_document ? "The source was kept intact because supplied wording may be requested for review. " : "No document-wide review protection was applied. "}`;
  if (audit?.stages && !singlePass) explanation += `Passage removal needs ${spanActions || keepScoring ? "the removal score" : audit.removal_rule === "joint_action_probability" ? "the combined probability of enabled removable roles" : "an enabled role to win"} above ${(audit.role_threshold * 100).toFixed(0)}%. `;
  if (spanActions) explanation += `A useful-information score of at least ${(audit.passage_information_threshold * 100).toFixed(0)}% or an actual-request score of at least 50% retains that same span. `;
  if (audit?.passage_execution === "role-then-candidate-guards-v1") explanation += "Roles are scored first. Only possible removals receive the separate information and request checks; unasked checks have no score. ";
  if (keepScoring) explanation += "A keep score assesses the effect of deleting each passage. Only possible deletions receive an independently phrased keep check; a check of 50% or higher retains the passage. Every substantive topic and request matters. These scores are experimental model judgments. ";
  const componentCount = audit?.role_stages?.reduce((total, stage) => total + (stage.component_count || 0), 0) || 0;
  if (componentCount) explanation += `${componentCount} clause-context checks can veto a whole-passage deletion. Every component must score incidental above the passage cutoff before its whole passage can be removed. They use enclosing sentences and the full message, and never authorize deletion themselves. `;
  if (!words && !audit?.block_pruning?.refinement_skip_reason) explanation = explanation.replaceAll("above 50%", `above ${(data.thresholds.passage * 100).toFixed(0)}%`);
  if (audit?.word_thresholds && words) explanation += `Word proposals need a deletion score above ${(audit.word_thresholds.delete * 100).toFixed(0)}% and content/review scores below ${(audit.word_thresholds.retain * 100).toFixed(0)}%. Their combined review needs preservation above that deletion cutoff and overall loss below the loss cutoff. Additional subject, value, constraint, and relation checks must each score loss below ${(audit.word_thresholds.review_loss * 100).toFixed(0)}%. `;
  if (words && audit?.candidate_readout === "word_function_roles-v1") explanation += "Word/pair proposals compete between dispensable wording, substantive content, and wording needed for review. Each proposal includes its exact local before/after excerpt. ";
  const goalFocused = data.prompt_version === "inline-task-focused-v1";
  if (data.remove_boilerplate && !goalFocused) explanation += spanActions ? "Sentence and clause decisions can remove ancillary material before optional word scoring. " : "Whole ancillary passages are judged by role. A word can carry literal meaning yet belong to a removable footer. ";
  if (data.remove_contact_details && !goalFocused) explanation += "Contact details needed for the issue, action, or text review are retained. " + (spanActions ? "Separately scored clauses can keep issue context while removing adjacent padding. " : words ? "Mixed passages stay for ordinary word scoring. " : "Mixed passages are kept whole. ");
  document.getElementById("decision-explanation").textContent = selection
    ? "The model selects passages in one request. Mixed sentences stay whole, and retained text is copied from the original."
    : explanation + "Cutoffs are experimental; model judgments can be wrong.";
  const passageScores = document.getElementById("passage-scores");
  passageScores.replaceChildren();
  const passageRows = (scoped || inlineScoring) && audit && !selection ? audit.role_passages || audit.candidates.filter(row => row.id.startsWith("p")) : [];
  passageScores.hidden = passageRows.length === 0;
  passageRows.forEach(row => {
    const card = document.createElement("div");
    card.className = "score-item" + (row.removed ? " score-removed" : "");
    const passage = document.createElement("p");
    passage.textContent = Array.from(source).slice(row.start, row.end).join("");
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
      if (row.budget_removed) details.push("ranked for token budget");
      if (row.information_probability != null) details.push(`useful info: ${(row.information_probability * 100).toFixed(1)}%`);
      if (row.author_intent_probability != null) details.push(`author request: ${(row.author_intent_probability * 100).toFixed(1)}%`);
      if (row.keep_probability != null) details.push(`keep score: ${(row.keep_probability * 100).toFixed(1)}%`);
      if (details.length) {
        const note = document.createElement("span");
        note.textContent = details.join(" · ");
        meta.append(note);
      }
    } else if (row.preserved != null) {
      const note = document.createElement("span");
      note.textContent = `Boilerplate: ${(row.preserved * 100).toFixed(1)}% · Case content: ${(row.information_loss * 100).toFixed(1)}%`;
      meta.append(note);
    } else if (row.role) {
      const note = document.createElement("span");
      note.textContent = row.role.replaceAll("_", " ");
      meta.append(note);
    }
    card.append(passage, meta);
    passageScores.append(card);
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
    const values = [row.passage, row.keep ? "Keep" : "Remove"];
    if (!selection) {
      const primary = keepScoring ? row.scores.keep_probability : row.scores.removable;
      const secondary = keepScoring ? row.scores.keep_confirmation : (inlineScoring && audit?.removal_rule === "inline_probability") ? row.scores.keep : row.scores.information;
      values.push(
        primary == null ? "—" : `${(primary * 100).toFixed(1)}%`,
        secondary == null ? "—" : `${(secondary * 100).toFixed(1)}%`
      );
    }
    const extraScore = (spanActions || audit?.removal_rule === "inline_verified_probability") ? row.scores.author_request : row.scores.context_required;
    if (!words && (scoped || audit?.removal_rule === "inline_verified_probability") && !keepScoring && !singlePass && !selection) values.push(extraScore == null ? "—" : `${(extraScore * 100).toFixed(1)}%`);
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
  updateBlockControl();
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
  modePicker.options[0].textContent = boilerplateSwitch.checked || contactSwitch.checked ? "Passages → words · experimental" : "Words/spans · experimental";
  clearResult();
}
boilerplateSwitch.addEventListener("change", scopeChanged);
contactSwitch.addEventListener("change", scopeChanged);
thoroughSwitch.addEventListener("change", () => { showThresholds(); clearResult(); });
blockSwitch.addEventListener("change", () => { updateBlockControl(); showThresholds(); clearResult(); });
function showThresholds() {
  document.getElementById("passage-threshold-value").textContent = `${passageThreshold.value}%`;
  document.getElementById("min-keep-value").textContent = Number(minKeepSlider.value) === 100 ? "100% (strict)" : `${minKeepSlider.value}%`;
  document.getElementById("passage-threshold-note").textContent = modelPicker.value === "openai" && modePicker.value === "sentences" && !thoroughSwitch.checked && !blockSwitch.checked && !goalInput.value.trim() && !maxTokensInput.value.trim() && granularityPicker.value === "sentence"
    ? "At 55% (with no goal or token budget), OpenAI uses one Responses request. Setting a goal, budget, granularity, or custom threshold uses OpenAI Decisions."
    : "Lower removes more passages. Higher keeps more.";
  document.getElementById("word-threshold-value").textContent = `${wordThreshold.value}%`;
  document.getElementById("word-threshold-note").textContent = Number(wordThreshold.value) === 100 ? "Keep all words. Passage cleanup still applies." : `Deletion above ${wordThreshold.value}%, content/review below ${100 - Number(wordThreshold.value)}%. Lower allows more edits.`;
  document.getElementById("word-threshold-control").hidden = modePicker.value !== "words";
}
[passageThreshold, wordThreshold, minKeepSlider].forEach(control => control.addEventListener("input", () => { showThresholds(); clearResult(); }));
[goalInput, maxTokensInput].forEach(control => control.addEventListener("input", () => { updateBlockControl(); showThresholds(); clearResult(); }));
granularityPicker.addEventListener("change", () => { showThresholds(); clearResult(); });
presetChips.forEach(chip => chip.addEventListener("click", () => {
  goalInput.value = chip.dataset.goal || "";
  updateBlockControl();
  showThresholds();
  clearResult();
}));
modelPicker.addEventListener("change", () => { showThresholds(); clearResult(); checkModel(); });
modePicker.addEventListener("change", () => {
  document.getElementById("workspace").classList.toggle("word-mode", modePicker.value === "words");
  document.getElementById("word-note").hidden = modePicker.value !== "words";
  showThresholds();
  updateBlockControl();
  clearResult();
});
cleanButton.addEventListener("click", async () => {
  if (busy || inputTooLong || !input.value.trim()) return;
  busy = true;
  input.readOnly = true;
  modelPicker.disabled = true;
  modePicker.disabled = true;
  boilerplateSwitch.disabled = true;
  contactSwitch.disabled = true;
  thoroughSwitch.disabled = true;
  blockSwitch.disabled = true;
  goalInput.disabled = true;
  granularityPicker.disabled = true;
  maxTokensInput.disabled = true;
  minKeepSlider.disabled = true;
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
  message("Checking and cleaning your text…");
  try {
    const reqBody = {
      text: input.value,
      model: modelPicker.value,
      mode: modePicker.value,
      remove_boilerplate: boilerplateSwitch.checked,
      remove_contact_details: contactSwitch.checked,
      thorough: thoroughSwitch.checked,
      block_first: blockSwitch.checked,
      passage_threshold: Number(passageThreshold.value) / 100,
      word_threshold: Number(wordThreshold.value) / 100,
    };
    if (modePicker.value !== "words" && !blockSwitch.checked) {
      reqBody.granularity = granularityPicker.value;
    }
    const goalValue = goalInput.value.trim();
    if (goalValue) reqBody.goal = goalValue;
    const budgetValue = maxTokensInput.value.trim();
    if (budgetValue) {
      const parsedBudget = Number(budgetValue);
      if (!Number.isInteger(parsedBudget) || parsedBudget < 1) {
        throw new Error("Max output tokens must be a positive whole number.");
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
      message(limits.length ? `No text was processed. ${describeLimit(limits[0])} Try a shorter section and keep related details together.` : "There were no passages to check. Your input is intact.", limits.length > 0);
      return;
    } else if (data.word_pruning?.final_material_check?.passed === false) {
      message("Proposed changes were rejected because material requested for review may be missing. The original was kept.");
    } else if (limits.length) {
      const partial = [];
      if (limits.some(limit => limit.stage === "block_refinement")) partial.push("Some blocks stayed whole.");
      if (limits.some(limit => limit.stage === "word_edits")) partial.push("Word edits were skipped. The passage result is available.");
      message([...partial, ...limits.map(describeLimit), "Review the result. For more detailed cleanup, try a shorter section."].join(" "));
    } else if (!data.text && (data.remove_boilerplate || data.remove_contact_details) && (data.mode === "sentences" || data.word_pruning?.scope_removals?.length)) {
      message(data.remove_contact_details ? "All text was removed under the selected passage policies." : "All text was classified as routine boilerplate and removed.");
      output.placeholder = "All text was removed under the selected policy.";
    } else if (!removed) {
      message(`The model kept every ${data.mode === "words" ? "word" : "passage"}. Open the decision inspector for details.`);
    } else if (data.budget_pruning && !data.budget_pruning.budget_met) {
      const bp = data.budget_pruning;
      message(`Removed ${removed} of ${data.decisions.length} passages, but ${bp.achieved_tokens} est. tokens remain (target ${bp.target_tokens}) because kept spans scored above the ${(bp.min_keep_probability * 100).toFixed(0)}% safety floor. Set safety floor to 100% for strict budget fitting.`);
    } else if (data.budget_pruning && data.budget_pruning.extra_spans_dropped > 0) {
      const bp = data.budget_pruning;
      message(`Removed ${removed} of ${data.decisions.length} passages (${bp.extra_spans_dropped} ranked for the ${bp.target_tokens}-token budget; ${bp.achieved_tokens} est. tokens kept).`);
    } else {
      message(`Removed ${removed} of ${data.decisions.length} ${data.mode === "words" ? "words" : "passages"}. Review the result.`);
    }
    const covBadge = data.coverage && data.coverage.windows_total > 1 ? ` · ${data.coverage.windows_assessed}/${data.coverage.windows_total} windows` : "";
    const budgetBadge = data.budget_pruning ? ` · ${data.budget_pruning.achieved_tokens}/${data.budget_pruning.target_tokens} est. tokens${data.budget_pruning.budget_met ? "" : " (floor kept facts)"}` : "";
    const redPct = Math.max(0, Math.min(100, data.stats.character_reduction * 100));
    metrics.textContent = `${redPct.toFixed(1)}% fewer characters · ${data.stats.elapsed_seconds.toFixed(2)}s${covBadge}${budgetBadge}`;
    kpiReduction.textContent = `${redPct.toFixed(1)}%`;
    kpiReductionBar.style.width = `${redPct.toFixed(1)}%`;
    kpiChars.textContent = `${data.stats.output_chars.toLocaleString()} / ${data.stats.input_chars.toLocaleString()}`;
    kpiBudget.textContent = data.budget_pruning
      ? `${data.budget_pruning.achieved_tokens}/${data.budget_pruning.target_tokens} est. tokens${data.budget_pruning.budget_met ? " · met" : " · floor kept facts"}`
      : `${data.source_map.length} verbatim slices`;
    kpiLatency.textContent = `${data.stats.elapsed_seconds.toFixed(2)}s`;
    kpiWindows.textContent = data.coverage
      ? `${data.coverage.windows_assessed}/${data.coverage.windows_total} window${data.coverage.windows_total === 1 ? "" : "s"} · ${(data.granularity || "sentence").replace("_", "-")}`
      : `${(data.granularity || "sentence").replace("_", "-")}`;
    kpiTokens.textContent = data.work.model_input_tokens == null
      ? `${data.work.questions} scores`
      : `${data.work.model_input_tokens.toLocaleString()} tok`;
    kpiRequests.textContent = `${data.work.requests} request${data.work.requests === 1 ? "" : "s"} · ${data.work.questions} scores`;
    kpiStrip.hidden = false;
    renderDecisions(data, input.value);
    work.hidden = false;
    const outputUnit = isRemoteModel() ? " model output tokens" : " model prompts";
    const evaluations = data.work.model_evaluations == null ? (data.work.model_prompts == null ? "" : " · " + data.work.model_prompts + outputUnit) : " · " + data.work.model_evaluations + " model evaluations · " + data.work.decision_slots + " isolated questions";
    const questionUnit = data.word_pruning?.removal_rule === "complete_sentence_selection" ? "passage and review decisions" : "decision scores";
    work.textContent = `${data.work.questions} ${questionUnit}${evaluations} · ${data.work.requests} requests${data.work.model_input_tokens == null ? "" : " · " + data.work.model_input_tokens.toLocaleString() + " model input tokens"}. Target-model tokens and monetary savings are not configured.`;
    checkModel();
  } catch (error) {
    message(error.name === "TimeoutError" ? "The request timed out. Your input is intact." : error.message, true);
  } finally {
    busy = false;
    input.readOnly = false;
    modelPicker.disabled = !modelsReady || modelPicker.options.length < 2;
    modePicker.disabled = false;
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
updateBlockControl();
loadModels();
