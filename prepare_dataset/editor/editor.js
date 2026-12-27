const byId = id => document.getElementById(id);
const editor = byId("editor");
const before = byId("before");
const after = byId("after");
const save = byId("save");
let questions = [];
let visible = [];
let filter = "all";
let selected = null;
let sample;
let busy = false;
let matches = [];

function error(message = "") {
  byId("error").textContent = message;
  byId("error").hidden = !message;
}

async function api(url, options) {
  const response = await fetch(url, {cache: "no-store", ...options});
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.error || "Ошибка сервера " + response.status);
  }
  return response.json();
}

function drawList() {
  const term = byId("search").value.trim().toLowerCase().replace(/^#/, "");
  visible = questions.filter(q => (filter === "all" || q[filter]) &&
    (!term || String(q.id) === term || q.text.toLowerCase().includes(term)));
  for (const button of document.querySelectorAll("[data-filter]")) {
    const key = button.dataset.filter;
    button.setAttribute("aria-pressed", key === filter);
    button.querySelector("span").textContent = questions.filter(q => key === "all" || q[key]).length;
  }
  const list = byId("list");
  list.replaceChildren();
  if (!visible.length) list.textContent = "Нет совпадений";
  for (const q of visible) {
    const item = document.createElement("button");
    item.setAttribute("aria-current", selected === q.id);
    item.title = q.text;
    const number = document.createElement("small");
    number.textContent = "#" + q.id;
    const title = document.createElement("span");
    title.textContent = q.text;
    const mark = document.createElement("i");
    if (q.saved) {
      mark.className = "saved";
      mark.textContent = "✓";
      mark.title = "Сохранено";
    } else if (q.problem) {
      mark.textContent = "●";
      mark.title = "Замечание Astra";
    }
    item.append(number, title, mark);
    item.onclick = () => chooseQuestion(q.id);
    list.append(item);
  }
  const index = visible.findIndex(q => q.id === selected);
  byId("prev").disabled = index <= 0;
  byId("next").disabled = index === visible.length - 1 || !visible.length;
}

// Longest common subsequence of YAML lines. Only one question is compared at a time.
function commonLines(left, right) {
  if (left.length * right.length > 2000000) return [];
  const lengths = Array.from({length: left.length + 1}, () => new Uint32Array(right.length + 1));
  for (let i = left.length - 1; i >= 0; i--) {
    for (let j = right.length - 1; j >= 0; j--) {
      lengths[i][j] = left[i] === right[j] ? lengths[i + 1][j + 1] + 1 :
        Math.max(lengths[i + 1][j], lengths[i][j + 1]);
    }
  }
  const pairs = [];
  let i = 0, j = 0;
  while (i < left.length && j < right.length) {
    if (left[i] === right[j]) pairs.push([i++, j++]);
    else if (lengths[i + 1][j] > lengths[i][j + 1]) i++;
    else j++;
  }
  return pairs;
}

function renderLines(container, lines, unchanged, changeClass) {
  const fragment = document.createDocumentFragment();
  lines.forEach((text, index) => {
    const row = document.createElement("div");
    row.className = unchanged.has(index) ? "line" : "line " + changeClass;
    row.dataset.line = index + 1;
    const key = container === before && text.match(/^(\s*(?:- )?)([\w'"]+:)(?=\s|$)/);
    if (key) {
      const label = document.createElement("b");
      label.textContent = key[2];
      row.append(key[1], label, text.slice(key[0].length));
    } else row.textContent = text;
    fragment.append(row);
  });
  container.replaceChildren(fragment);
}

function dirty() {
  return sample && editor.value !== (sample.saved || sample.converted ? sample.current : sample.proposed);
}

function render() {
  const previousScroll = before.scrollTop;
  const left = sample.original.replace(/\n$/, "").split("\n");
  const right = editor.value.replace(/\n$/, "").split("\n");
  matches = commonLines(left, right);
  renderLines(before, left, new Set(matches.map(pair => pair[0])), "removed");
  renderLines(after, right, new Set(matches.map(pair => pair[1])), "added");
  // The textarea scrolls through a final blank line even though it isn't a diff row.
  after.classList.toggle("trailing-newline", editor.value.endsWith("\n"));
  after.scrollTop = editor.scrollTop;
  before.scrollTop = previousScroll;
  const added = right.length - matches.length;
  const removed = left.length - matches.length;
  byId("stats").textContent = "+" + added + "  −" + removed;
  byId("jump").disabled = !added && !removed;
  byId("original").disabled = editor.value === sample.original;
  byId("proposed").disabled = !sample.ready || editor.value === sample.proposed;
  byId("status").textContent = dirty() ? "Есть правки" : sample.saved ? "Сохранено" :
    added ? "Черновик Astra" : "";
  save.disabled = busy || (sample.saved && editor.value === sample.current);
}

// Follow common lines so that a long insertion does not scroll past the old text.
function syncScroll(fromEditor) {
  after.scrollTop = editor.scrollTop;
  if (!byId("sync").checked || !matches.length) return;
  const source = fromEditor ? after : before;
  const destination = fromEditor ? before : after;
  const target = fromEditor ? before : editor;
  const col = fromEditor ? 1 : 0;
  const first = source.children[0].offsetTop;
  const otherFirst = destination.children[0].offsetTop;
  let position = source.scrollTop;
  for (const pair of matches) {
    const anchor = source.children[pair[col]].offsetTop - first;
    const other = destination.children[pair[1 - col]].offsetTop - otherFirst;
    if (anchor > source.scrollTop) {
      position = Math.min(position, other);
      break;
    }
    position = other + source.scrollTop - anchor;
  }
  target.scrollTop = position;
}

let scrollSource = editor;
for (const pane of [before, editor]) {
  for (const action of ["wheel", "pointerdown", "keydown", "touchstart"]) {
    pane.addEventListener(action, () => { scrollSource = pane; }, {passive: true});
  }
  pane.onscroll = () => {
    if (pane === editor) after.scrollTop = editor.scrollTop;
    if (scrollSource === pane) syncScroll(pane === editor);
  };
}

async function openQuestion(id) {
  if (busy || id === selected || id == null) return;
  if (dirty() && !confirm("Отменить несохранённые правки и перейти к другому вопросу?")) return;
  busy = true;
  editor.readOnly = true;
  save.disabled = true;
  error();
  try {
    sample = await api("/api/questions/" + id);
    byId("path").textContent = sample.path;
    selected = id;
    const q = questions[id];
    q.saved = sample.saved;
    q.ready = sample.ready;
    q.problem = Boolean(sample.problem);
    history.replaceState(null, "", "#" + id);
    byId("number").textContent = "#" + id;
    byId("question").textContent = q.text;
    byId("report").classList.toggle("warning", q.problem);
    byId("report").open = q.problem;
    byId("summary").textContent = q.problem ? "Проблема в оценке" :
      q.ready ? "Серьёзных проблем не найдено" : "Нет результата анализа";
    byId("problem").textContent = sample.problem || "";
    editor.disabled = false;
    scrollSource = editor;
    editor.value = sample.saved || sample.converted ? sample.current : sample.proposed;
    error(sample.missing.join("\n"));
    editor.scrollTop = before.scrollTop = 0;
    drawList();
    if (picker.open) scrollToSelected();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    editor.readOnly = false;
    if (sample) render();
  }
  if (selected === id && !byId("jump").disabled) byId("jump").click();
}

async function persist() {
  if (busy || save.disabled) return;
  busy = true;
  save.disabled = true;
  editor.readOnly = true;
  error();
  try {
    const result = await api("/api/questions/" + selected, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: editor.value, revision: sample.revision})
    });
    sample.saved = true;
    sample.current = result.current;
    sample.revision = result.revision;
    editor.value = result.current;
    questions[selected].text = result.text;
    questions[selected].saved = true;
    byId("question").textContent = result.text;
    drawList();
  } catch (e) {
    error(e.message);
  } finally {
    busy = false;
    editor.readOnly = false;
    render();
  }
}

function replaceDraft(key) {
  if (!sample || busy || (dirty() && !confirm("Заменить текущие правки?"))) return;
  editor.value = sample[key];
  error();
  render();
}

byId("jump").onclick = () => {
  const addition = after.querySelector(".added");
  const row = addition || before.querySelector(".removed");
  if (!row) return;
  const pane = addition ? editor : before;
  scrollSource = pane;
  pane.scrollTop = row.offsetTop - row.parentElement.firstChild.offsetTop - 105;
  syncScroll(Boolean(addition));
};
byId("original").onclick = () => replaceDraft("original");
byId("proposed").onclick = () => replaceDraft("proposed");
const picker = byId("picker");
function scrollToSelected() {
  byId("list").querySelector('[aria-current="true"]')?.scrollIntoView({block: "nearest"});
}
function closePicker() {
  picker.open = false;
  picker.querySelector("summary").focus();
}
function chooseQuestion(id) {
  if (id == null || busy) return;
  closePicker();
  openQuestion(id);
}
picker.ontoggle = () => {
  if (picker.open) {
    byId("search").focus();
    byId("search").select();
    scrollToSelected();
  }
};
document.addEventListener("click", event => {
  if (!event.composedPath().includes(picker)) picker.open = false;
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && picker.open) closePicker();
});
byId("search").oninput = drawList;
byId("search").onkeydown = event => {
  if (event.key === "Enter") chooseQuestion(visible[0]?.id);
};
for (const button of document.querySelectorAll("[data-filter]")) {
  button.onclick = () => {
    filter = button.dataset.filter;
    drawList();
    if (!visible.some(q => q.id === selected)) openQuestion(visible[0]?.id);
  };
}
byId("prev").onclick = () => openQuestion(visible[visible.findIndex(q => q.id === selected) - 1]?.id);
byId("next").onclick = () => openQuestion(visible[visible.findIndex(q => q.id === selected) + 1]?.id);
editor.oninput = () => {
  error();
  render();
};
save.onclick = persist;
window.onbeforeunload = event => {
  if (dirty() || (busy && sample)) event.preventDefault();
};
window.onkeydown = event => {
  if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    persist();
  }
};
async function init() {
  questions = await api("/api/questions");
  drawList();
  const id = Number(location.hash.slice(1));
  await openQuestion(questions[id]?.id ?? 0);
}
init().catch(e => error(e.message));

byId("preview").onclick = async () => {
  if (busy || !sample) return;
  const dialog = byId("fragments");
  const quotes = byId("quotes");
  quotes.textContent = "Проверка…";
  dialog.showModal();
  byId("preview").disabled = true;
  try {
    const rows = await api("/api/preview", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: editor.value})
    });
    quotes.textContent = rows.length ? "" : "Нет фрагментов";
    for (const row of rows) {
      const section = document.createElement("details");
      const title = document.createElement("summary");
      const lines = row.matches.map(m => m.line).join(", ");
      title.textContent = row.doc + ".md · стр. " + lines + " — " + row.loc;
      section.append(title);
      section.open = row.matches.length > 1;
      section.classList.toggle("warning", section.open);
      for (const match of row.matches) {
        const pre = document.createElement("pre");
        pre.textContent = match.text;
        section.append(pre);
      }
      quotes.append(section);
    }
  } catch (e) {
    quotes.textContent = e.message;
  } finally {
    byId("preview").disabled = false;
  }
};
