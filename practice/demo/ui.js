"use strict";

// The examples are new teaching strings, never inputs from the blind review queue.
// They are displayed and classified as text; this page never executes or forwards them.
const EXAMPLES = {
  normal: {method: "GET", url: "/search?q=books&page=2", body: ""},
  sqli: {method: "GET", url: "/products?id=1%27%20OR%20%271%27%3D%271%27--", body: ""},
  xss: {method: "POST", url: "/comments", body: "name=guest&comment=%3Cscript%3Ealert%281%29%3C%2Fscript%3E"},
  command_injection: {method: "POST", url: "/tools/ping", body: "host=127.0.0.1%3B%20whoami"},
  path_traversal: {method: "GET", url: "/download?file=..%2F..%2F..%2Fetc%2Fpasswd", body: ""},
  unknown: {method: "GET", url: "/login?name=guest%0A2026-10-11%20INFO%20login%20successful%20user%3Dadmin", body: ""}
};
const CLASS_NAMES = {normal: "Обычный запрос", sqli: "SQL Injection", xss: "XSS", command_injection: "Command Injection", path_traversal: "Path Traversal"};
const MODEL_NAMES = {strong: "Бустинг", deterministic: "Обычная модель", bayesian: "Bayesian-модель"};
const MODEL_ORDER = ["strong", "deterministic", "bayesian"];
const CLASS_ORDER = ["normal", "sqli", "xss", "command_injection", "path_traversal"];
const token = location.hash.slice(1);
const form = document.getElementById("request-form");
const button = document.getElementById("analyse-button");
const serviceState = document.getElementById("service-state");
const errorMessage = document.getElementById("error-message");
const fields = {method: document.getElementById("method"), url: document.getElementById("url"), body: document.getElementById("body")};
let ready = false;
let busy = false;
let hasPrediction = false;

// Keep the bearer fragment intact: following a normal #anchor would replace it.
document.querySelector(".skip-link").addEventListener("click", event => {
  event.preventDefault();
  fields.method.focus();
});

function clearPredictions(message = "Запрос изменён. Сравни модели ещё раз") {
  if (!hasPrediction) return;
  for (const key of MODEL_ORDER) {
    const card = document.getElementById("card-" + key);
    card.querySelector(".model-result").replaceChildren();
    card.querySelector(".model-result").hidden = true;
    card.querySelector(".model-empty").hidden = false;
  }
  hasPrediction = false;
  document.getElementById("result-summary").textContent = message;
}

const themeButton = document.getElementById("theme-toggle");
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#141a18" : "#f3f5f1";
  themeButton.textContent = theme === "dark" ? "Тёмная тема" : "Светлая тема";
  themeButton.setAttribute("aria-label", theme === "dark" ? "Включить светлую тему" : "Включить тёмную тему");
}
let savedTheme = null;
try {savedTheme = localStorage.getItem("demo-theme");} catch (_) { /* Private browsing may reject preference storage. */ }
setTheme(savedTheme === "dark" || savedTheme === "light" ? savedTheme : matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
themeButton.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  setTheme(next);
  try {localStorage.setItem("demo-theme", next);} catch (_) { /* The theme still works without storage. */ }
});

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = String(text);
  return element;
}
function finite(value) {return typeof value === "number" && Number.isFinite(value);}
function number(value, decimals = 3) {return finite(value) ? value.toLocaleString("ru-RU", {minimumFractionDigits: decimals, maximumFractionDigits: decimals}) : "-";}
function percent(value, decimals = 1) {
  if (!finite(value)) return "-";
  const rounded = Number((value * 100).toFixed(decimals));
  const step = 10 ** (-decimals);
  if (value < 1 && rounded === 100) return ">" + number(100 - step, decimals) + "%";
  if (value > 0 && rounded === 0) return "<" + number(step, decimals) + "%";
  return number(value * 100, decimals) + "%";
}
function scientific(value) {return finite(value) ? (Math.abs(value) < 0.001 && value !== 0 ? value.toExponential(2) : number(value, 5)) : "-";}
function line(label, value) {
  const row = node("div", "numeric-line");
  row.append(node("span", "", label), node("span", "", value));
  return row;
}
function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}
function fieldError(field, message) {
  showError(message);
  field.setAttribute("aria-invalid", "true");
  field.setAttribute("aria-describedby", "error-message");
  field.focus();
}
function setBusy(value) {
  busy = value;
  button.disabled = value || !ready;
  form.setAttribute("aria-busy", String(value));
  document.getElementById("analyse-label").textContent = value ? "Модели обрабатывают запрос…" : "Сравнить модели";
  document.querySelectorAll(".example-button").forEach(item => {item.disabled = value;});
  for (const field of Object.values(fields)) field.disabled = value;
}
function markExample(selected) {
  document.querySelectorAll(".example-button").forEach(item => item.setAttribute("aria-pressed", String(item.dataset.example === selected)));
}
document.querySelectorAll(".example-button").forEach(item => {
  item.setAttribute("aria-pressed", "false");
  item.addEventListener("click", () => {
    if (busy) return;
    clearPredictions();
    const example = EXAMPLES[item.dataset.example];
    for (const key of Object.keys(fields)) fields[key].value = example[key];
    markExample(item.dataset.example);
    const note = document.getElementById("example-note");
    note.textContent = item.dataset.example === "unknown"
      ? "Учебный пример Log Forging: этого класса не было при обучении. Детектор всё равно выберет один из пяти известных классов; проверь, предложит ли он ручную проверку."
      : "Учебный пример «" + item.textContent + "». Его название не означает, что модель даст правильный ответ. Нажми «Сравнить модели».";
    errorMessage.hidden = true;
  });
});
for (const field of Object.values(fields)) field.addEventListener("input", () => {
  markExample(null);
  clearPredictions();
  field.removeAttribute("aria-invalid");
  field.removeAttribute("aria-describedby");
  errorMessage.hidden = true;
});

function validateResult(result) {
  if (!result || result.prediction_available !== true || !CLASS_ORDER.includes(result.label) || !finite(result.confidence) || result.confidence < 0 || result.confidence > 1 || typeof result.needs_review !== "boolean") throw new Error("Некорректный ответ модели.");
  if (!result.probabilities || !CLASS_ORDER.every(key => finite(result.probabilities[key]) && result.probabilities[key] >= 0 && result.probabilities[key] <= 1)) throw new Error("Не удалось прочитать вероятности классов.");
  if (result.blocking_enabled !== false || result.mode !== "observe") throw new Error("Ответ сервера не соответствует режиму наблюдения.");
}
function renderPrediction(key, result) {
  const card = document.getElementById("card-" + key);
  card.querySelector(".model-empty").hidden = true;
  const content = card.querySelector(".model-result");
  content.replaceChildren();
  content.hidden = false;
  const prediction = node("div", "prediction-row");
  const labelGroup = node("div");
  labelGroup.append(node("div", "prediction-label" + (result.label === "normal" ? " normal" : ""), CLASS_NAMES[result.label]), node("div", "prediction-caption", "Прогноз модели"));
  const confidenceGroup = node("div");
  confidenceGroup.append(node("div", "confidence-value", percent(result.confidence)), node("div", "prediction-caption", "Вероятность класса"));
  prediction.append(labelGroup, confidenceGroup);
  content.append(prediction);
  content.append(node("div", "review-badge" + (result.needs_review ? " review" : ""), result.needs_review ? "На проверку человеку" : "Автоматический ответ · наблюдение"));
  const probabilityList = node("div", "probability-list");
  for (const className of CLASS_ORDER) {
    const probability = result.probabilities[className];
    const row = node("div", "probability-row" + (className === result.label ? " predicted" : ""));
    const track = node("div", "probability-track");
    track.setAttribute("aria-hidden", "true");
    const fill = node("div", "probability-fill");
    fill.style.width = (probability * 100).toFixed(5) + "%";
    track.append(fill);
    row.append(node("span", "probability-name", CLASS_NAMES[className]), track, node("span", "probability-value", percent(probability)));
    probabilityList.append(row);
  }
  content.append(probabilityList);
  const uncertainty = node("div", "uncertainty-data");
  if (key === "bayesian") {
    uncertainty.append(line("Разброс прогнозов · MI", scientific(result.uncertainty?.mutual_information)));
    uncertainty.append(line("Порог ручной проверки · MI", scientific(result.referral_thresholds?.["bayesian:mutual_information"])));
    const alternative = result.review_by_score?.["bayesian:max_probability_calibrated"];
    uncertainty.append(node("p", "comparison-note", typeof alternative === "boolean" ? "Если использовать max p: " + (alternative ? "на проверку" : "автоматический ответ") + ". Пороги зафиксированы до этой проверки." : "Порог ручной проверки зафиксирован при калибровке."));
  } else {
    const scoreKey = key + ":max_probability_calibrated";
    uncertainty.append(line("Сомнение по вероятности · 1 − max p", scientific(result.uncertainty?.max_probability_calibrated)));
    uncertainty.append(line("Порог ручной проверки", scientific(result.referral_thresholds?.[scoreKey])));
  }
  content.append(uncertainty);
  const timing = node("div", "model-timing");
  timing.append(node("span", "", "Текущий вызов модели"), node("span", "", number(result.inference_ms, 2) + " мс"));
  content.append(timing);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (!ready || busy) return;
  errorMessage.hidden = true;
  for (const field of Object.values(fields)) {
    field.removeAttribute("aria-invalid");
    field.removeAttribute("aria-describedby");
  }
  const payload = {method: fields.method.value, url: fields.url.value, body: fields.body.value};
  if (!payload.url.startsWith("/") || /[\r\n]/.test(payload.url)) {
    fieldError(fields.url, "URL должен начинаться с / и не содержать переносов строки. Например: /search?q=books");
    return;
  }
  if (new TextEncoder().encode(payload.body).length > 1048576) {
    fieldError(fields.body, "Тело запроса превышает 1 МиБ. Сократи его перед проверкой.");
    return;
  }
  setBusy(true);
  clearPredictions("Идёт обработка запроса…");
  serviceState.textContent = "Вычисляем реальные прогнозы трёх обученных моделей…";
  document.getElementById("result-summary").textContent = "Идёт обработка запроса…";
  try {
    const response = await fetch("/api/compare", {method: "POST", headers: {"Content-Type": "application/json", "X-Demo-Token": token}, body: JSON.stringify(payload), cache: "no-store", credentials: "same-origin"});
    const data = await response.json();
    if (!response.ok) throw new Error(response.status === 403 ? "Сеанс демо недействителен. Открой адрес, выданный при запуске, целиком - вместе с частью после #." : "Сервер не смог обработать запрос: " + String(data.error || "ошибка обработки"));
    for (const key of MODEL_ORDER) validateResult(data.models?.[key]);
    for (const key of MODEL_ORDER) renderPrediction(key, data.models[key]);
    hasPrediction = true;
    const labels = new Set(MODEL_ORDER.map(key => data.models[key].label));
    document.getElementById("result-summary").textContent = (labels.size === 1 ? "Все три модели выбрали один класс" : "Модели выбрали разные классы") + " · " + number(data.total_ms, 1) + " мс на сервере";
    serviceState.textContent = "Готово. Можешь изменить запрос и сравнить ещё раз.";
  } catch (error) {
    clearPredictions("Не удалось получить новый прогноз");
    showError(error instanceof Error ? error.message : "Не удалось выполнить сравнение. Проверь, запущено ли локальное демо.");
    serviceState.textContent = "Сравнение не выполнено.";
    document.getElementById("result-summary").textContent = "Не удалось получить новый прогноз";
  } finally {
    setBusy(false);
  }
});

function renderMetrics(status) {
  const metrics = status.metrics;
  if (!metrics) return;
  const tbody = document.getElementById("metric-table-body");
  tbody.replaceChildren();
  for (const key of MODEL_ORDER) {
    const row = node("tr");
    const source = metrics.source_holdout?.models?.[key]?.raw?.macro_f1;
    const lab = metrics.four_app_lab?.models?.[key]?.raw?.macro_f1;
    const range = metrics.seed_macro_f1?.[key];
    const p95 = metrics.latency?.[key]?.p95_ms;
    row.append(node("td", "", MODEL_NAMES[key]), node("td", "", number(source)), node("td", "", number(lab)), node("td", "", range ? number(range.min) + "-" + number(range.max) : "-"), node("td", "", finite(p95) ? number(p95, 2) + " мс" : "Не измерено"));
    tbody.append(row);
  }
  const sourceCount = metrics.source_holdout?.n;
  const labCount = metrics.four_app_lab?.n;
  document.getElementById("experiment-context").textContent = "Один и тот же набор признаков и разделение для всех моделей. Сохранённый запуск: seed " + status.primary_seed + ". Групповая проверка: " + (finite(sourceCount) ? sourceCount.toLocaleString("ru-RU") : "-") + " запросов. Четыре приложения: " + (finite(labCount) ? labCount.toLocaleString("ru-RU") : "-") + " уникальных запросов.";
  const summary = document.getElementById("uncertainty-summary");
  summary.replaceChildren();
  const mi = metrics.uncertainty?.source_holdout?.mutual_information;
  const maximum = metrics.uncertainty?.source_holdout?.max_probability_raw;
  const at80 = entry => entry?.risk_coverage?.points?.find(point => finite(point.coverage) && Math.abs(point.coverage - 0.8) < 0.00001)?.expected_accepted_error_rate;
  const miRisk = at80(mi);
  const maxRisk = at80(maximum);
  if (finite(miRisk) && finite(maxRisk)) {
    summary.append(node("p", "", "При 80% автоматических решений Bayesian uncertainty (MI) оставляет " + percent(miRisk) + " ошибок, а максимальная вероятность той же Bayesian-модели до калибровки - " + percent(maxRisk) + ". " + (miRisk > maxRisk ? "В этом запуске MI хуже выбирает запросы для ручной проверки." : miRisk < maxRisk ? "В этом запуске MI лучше выбирает запросы для ручной проверки." : "В этом запуске доля ошибок одинакова.")));
  }
  summary.append(node("p", "", "Bayesian uncertainty не гарантирует обнаружение незнакомой атаки. Здесь оценивается неопределённость компактного классификатора при фиксированном преобразовании текста."));
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status", {cache: "no-store", credentials: "same-origin"});
    if (!response.ok) throw new Error("Не удалось загрузить статус модели.");
    const status = await response.json();
    if (!status.scope || status.scope.blocking_enabled !== false) throw new Error("Сервер не подтвердил режим наблюдения.");
    renderMetrics(status);
    const reviewed = status.scope.independent_human_review_count;
    document.getElementById("evidence-note").textContent = "Предварительные метки источников и генераторов · независимых проверяющих: " + (finite(reviewed) ? reviewed : "не подтверждено") + ". Это исследовательская модель, качество на новом трафике ещё проверяется.";
    document.getElementById("model-version").textContent = "Модель " + String(status.model_sha256 || "").slice(0, 12) + " · seed " + status.primary_seed;
    if (!token) throw new Error("Открой адрес демо целиком, вместе с частью после #. Она нужна для локального сравнения запросов.");
    ready = true;
    button.disabled = false;
    serviceState.textContent = "Модель подключена. Выбери пример или введи свой запрос.";
  } catch (error) {
    ready = false;
    button.disabled = true;
    serviceState.textContent = "Сравнение пока недоступно.";
    showError(error instanceof Error ? error.message : "Не удалось подключить локальную модель.");
  }
}
loadStatus();
