"use strict";
const $ = (id) => document.getElementById(id);
const classes = ["CNV", "DME", "Drusen", "Normal"];
let result = null;
let current = 0;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function view(map) {
  $("original").setAttribute("aria-pressed", String(!map));
  $("overlay").setAttribute("aria-pressed", String(map));
  if (!result) return;
  $("scan").src = map ? result.activation_overlay : result.input_preview;
  $("scan").alt = map
    ? "Relative class activation over the processed scan"
    : "Processed OCT input";
  $("scan").hidden = false;
  $("empty").hidden = true;
}
function scores() {
  $("scores").replaceChildren();
  for (const label of classes) {
    const p = result.scores[label];
    const row = element(
      "div",
      undefined,
      "row" + (label === result.prediction ? " lead" : ""),
    );
    const rail = element("div", undefined, "rail");
    const fill = element("div", undefined, "fill");
    fill.style.width = 100 * p + "%";
    rail.append(fill);
    row.append(
      element("span", label),
      rail,
      element("strong", (100 * p).toFixed(1) + "%"),
    );
    $("scores").append(row);
  }
}
async function analyze(fileOrPath, source, example) {
  const ticket = ++current;
  result = null;
  $("status").textContent = "";
  $("winner").textContent = "Analyzing…";
  $("full-name").textContent = "";
  $("scores").replaceChildren();
  $("source").textContent = source;
  $("scan").hidden = true;
  $("empty").hidden = false;
  $("empty").textContent = "Processing scan…";
  $("overlay").disabled = true;
  view(false);
  for (const button of $("examples").children)
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.label === example),
    );
  try {
    let blob;
    if (typeof fileOrPath === "string") {
      const sample = await fetch(fileOrPath);
      if (!sample.ok) throw new Error("The example could not be loaded.");
      blob = await sample.blob();
    } else {
      blob = fileOrPath;
    }
    if (blob.size > 8 * 1024 * 1024)
      throw new Error("Choose an image of up to 8 MiB.");
    const next = await localPrediction(blob);
    if (ticket !== current) return;
    result = next;
    $("winner").textContent = result.prediction;
    $("full-name").textContent = result.name;
    $("overlay").disabled = false;
    scores();
    view(false);
  } catch (error) {
    if (ticket !== current) return;
    $("winner").textContent = "No result";
    $("empty").textContent = "Select another scan";
    $("status").textContent = error.message;
  }
}
function samplePath(label) {
  return "./examples/" + label.toLowerCase() + ".png";
}
for (const label of classes) {
  const button = element("button");
  button.dataset.label = label;
  const thumb = element("img");
  thumb.src = samplePath(label);
  thumb.alt = "";
  button.append(thumb, element("span", label));
  button.onclick = () =>
    analyze(samplePath(label), "Reference · " + label, label);
  $("examples").append(button);
}
$("upload").onchange = (e) => {
  const file = e.target.files[0];
  if (file) analyze(file, file.name, null);
  e.target.value = "";
};
$("original").onclick = () => view(false);
$("overlay").onclick = () => view(true);

function table(headers, rows, diagonal) {
  const t = element("table");
  const h = element("tr");
  for (const title of headers) h.append(element("th", title));
  t.append(h);
  rows.forEach((row, i) => {
    const tr = element("tr");
    row.forEach((v, j) =>
      tr.append(
        element(j ? "td" : "th", v, diagonal && i + 1 === j ? "diag" : ""),
      ),
    );
    t.append(tr);
  });
  return t;
}
async function benchmark() {
  try {
    const response = await fetch("./metrics.json");
    if (!response.ok) throw new Error();
    const m = await response.json();
    const pct = (v) => (100 * v).toFixed(1) + "%";
    $("summary").replaceChildren();
    for (const [name, value] of [
      ["Test accuracy", pct(m.test.accuracy)],
      ["Macro F1", m.test.macro_f1.toFixed(3)],
      ["Macro ROC-AUC", m.test.macro_auc.toFixed(3)],
    ]) {
      const card = element("article");
      card.append(element("span", name), element("strong", value));
      $("summary").append(card);
    }
    $("matrix").replaceChildren(
      table(
        ["Actual / predicted", ...classes],
        m.test.confusion.map((r, i) => [classes[i], ...r]),
        true,
      ),
    );
    $("comparison").replaceChildren(
      table(
        ["Model", "Accuracy", "Macro F1", "AUC"],
        [
          ["Logistic regression", m.baseline],
          ["Residual CNN", m.test],
        ].map(([n, v]) => [
          n,
          pct(v.accuracy),
          v.macro_f1.toFixed(3),
          v.macro_auc.toFixed(3),
        ]),
        false,
      ),
    );
  } catch {
    $("summary").textContent = "Benchmark data could not be loaded.";
  }
}
function tab(isBench) {
  $("scan-section").hidden = isBench;
  $("bench-section").hidden = !isBench;
  $("scan-tab").setAttribute("aria-pressed", String(!isBench));
  $("bench-tab").setAttribute("aria-pressed", String(isBench));
  if (isBench) benchmark();
}
$("scan-tab").onclick = () => tab(false);
$("bench-tab").onclick = () => tab(true);
analyze(samplePath("CNV"), "Reference · CNV", "CNV");
