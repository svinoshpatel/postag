"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const el = (id) => document.getElementById(id);
const labels = {
  accuracy: "Accuracy",
  macro_f1: "Macro-F1",
  mcc: "MCC",
  balanced_accuracy: "Balanced accuracy",
  adjusted_balanced_accuracy: "Adjusted BA",
};
const fmt = (x) =>
  x === null || x === undefined
    ? "—"
    : typeof x === "number"
      ? Number.isInteger(x)
        ? String(x)
        : x.toFixed(5)
      : String(x);
function options(id, items) {
  el(id).replaceChildren(
    ...items.map(([value, text]) => {
      const o = document.createElement("option");
      o.value = value;
      o.textContent = text;
      return o;
    }),
  );
}
function table(id, headers, rows) {
  const t = el(id);
  t.replaceChildren();
  const head = t.createTHead().insertRow();
  headers.forEach((h, i) => {
    const th = document.createElement("th");
    th.textContent = h;
    th.title = "Натисніть для сортування";
    let asc = true;
    th.onclick = () => {
      const ordered = [...rows].sort((a, b) =>
        typeof a[i] === "number" && typeof b[i] === "number"
          ? a[i] - b[i]
          : fmt(a[i]).localeCompare(fmt(b[i])),
      );
      if (!asc) ordered.reverse();
      asc = !asc;
      body(ordered);
    };
    head.append(th);
  });
  function body(rs) {
    if (t.tBodies[0]) t.tBodies[0].remove();
    const tb = t.createTBody();
    rs.forEach((row) => {
      const tr = tb.insertRow();
      row.forEach((x) => {
        const td = tr.insertCell();
        td.textContent = fmt(x);
      });
    });
  }
  body(rows);
}
function svgChart(
  id,
  points,
  xlabel,
  ylabel,
  xmin = 0,
  ymin = 0,
  diagonal = false,
  bars = false,
) {
  const ns = "http://www.w3.org/2000/svg";
  const s = document.createElementNS(ns, "svg");
  s.setAttribute("viewBox", "0 0 350 285");
  s.setAttribute("role", "group");
  s.setAttribute("aria-label", xlabel + " / " + ylabel);
  function node(tag, attrs, text) {
    const n = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, String(v)));
    if (text !== undefined) n.textContent = text;
    s.append(n);
    return n;
  }
  const px = (x) => 48 + ((x - xmin) / (1 - xmin)) * 282,
    py = (y) => 238 - ((y - ymin) / (1 - ymin)) * 210;
  for (let i = 0; i <= 4; i++) {
    const x = xmin + ((1 - xmin) * i) / 4,
      y = ymin + ((1 - ymin) * i) / 4;
    node("line", { x1: px(x), y1: 28, x2: px(x), y2: 238, stroke: "#e1e7ed" });
    node("line", { x1: 48, y1: py(y), x2: 330, y2: py(y), stroke: "#e1e7ed" });
    node("text", { x: px(x), y: 253, "text-anchor": "middle" }, x.toFixed(2));
    node("text", { x: 43, y: py(y) + 3, "text-anchor": "end" }, y.toFixed(2));
  }
  node("text", { x: 190, y: 277, "text-anchor": "middle" }, xlabel);
  node("text", { x: 48, y: 15 }, ylabel);
  if (diagonal)
    node("line", {
      x1: px(xmin),
      y1: py(xmin),
      x2: px(1),
      y2: py(1),
      stroke: "#677d90",
      "stroke-dasharray": "4 4",
    });
  const valid = points.filter(
    (p) => p.x !== null && p.y !== null && p.x >= xmin && p.y >= ymin,
  );
  if (!bars && !diagonal)
    node("polyline", {
      points: valid.map((p) => `${px(p.x)},${py(p.y)}`).join(" "),
      fill: "none",
      stroke: "#217a72",
      "stroke-width": 2,
    });
  const tooltip = document.createElement("div");
  tooltip.className = "chart-tooltip";
  tooltip.id = `${id}-tooltip`;
  tooltip.setAttribute("role", "tooltip");
  tooltip.hidden = true;
  function hideTooltip() {
    tooltip.hidden = true;
  }
  function showTooltip(point, mark, event) {
    tooltip.textContent = `${xlabel} = ${point.x}\n${ylabel} = ${point.y}\n${point.tip}`;
    tooltip.hidden = false;
    const bounds = mark.getBoundingClientRect();
    const x = event?.clientX ?? bounds.left + bounds.width / 2;
    const y = event?.clientY ?? bounds.top + bounds.height / 2;
    tooltip.style.left = `${Math.max(8, Math.min(x + 12, window.innerWidth - tooltip.offsetWidth - 8))}px`;
    tooltip.style.top = `${Math.max(8, Math.min(y + 12, window.innerHeight - tooltip.offsetHeight - 8))}px`;
  }
  s.addEventListener("pointerleave", hideTooltip);
  valid.forEach((p) => {
    const n = bars
      ? node("rect", {
          x: px(p.x) - 3,
          y: py(p.y),
          width: 6,
          height: 238 - py(p.y),
          fill: "#568bb5",
        })
      : node("circle", {
          cx: px(p.x),
          cy: py(p.y),
          r: 5,
          stroke: "transparent",
          "stroke-width": 12,
          "pointer-events": "all",
          fill: p.n < 30 ? "#b57a1b" : "#217a72",
        });
    n.setAttribute("tabindex", "0");
    n.setAttribute(
      "aria-label",
      `${xlabel} = ${p.x}, ${ylabel} = ${p.y}, ${p.tip}`,
    );
    n.setAttribute("aria-describedby", tooltip.id);
    n.addEventListener("pointerenter", (event) => showTooltip(p, n, event));
    n.addEventListener("pointermove", (event) => showTooltip(p, n, event));
    n.addEventListener("pointerleave", hideTooltip);
    n.addEventListener("focus", () => showTooltip(p, n));
    n.addEventListener("blur", hideTooltip);
    n.addEventListener("click", (event) => showTooltip(p, n, event));
    n.addEventListener("keydown", (event) => {
      if (event.key === "Escape") hideTooltip();
    });
  });
  el(id).replaceChildren(s, tooltip);
}
el("provenance").textContent =
  `${D.split} · критерій вибору ${D.selection_metric} · gate ${D.selected.gate}, final ${D.selected.final}, control ${D.selected.gold_control}. MCC та adjusted BA подано числами; accuracy, F1 та BA — частками 0–1.`;
table(
  "models",
  [
    "Модель",
    ...D.metrics.map((m) => labels[m]),
    "Токенів",
    "Підтриманих класів",
    "OOV accuracy",
    "Без PUNCT accuracy",
  ],
  Object.entries(D.models).map(([k, v]) => [
    k,
    ...D.metrics.map((m) => v[m]),
    v.token_count,
    v.supported_class_count,
    v.oov.accuracy,
    v.non_punctuation.accuracy,
  ]),
);
if (D.comparison)
  el("comparison").textContent =
    `Final − gate: ${fmt(D.comparison.final_minus_gate_pp)} в. п. accuracy. Final − control: ${fmt(D.comparison.final_minus_gold_control_pp)} в. п. 95% bootstrap: ${fmt(D.comparison.bootstrap.lower_pp)} … ${fmt(D.comparison.bootstrap.upper_pp)} в. п. Одиниця: ${D.comparison.bootstrap.unit_type}. Інтервал характеризує невизначеність вибірки оцінювання.`;
options(
  "metric",
  D.metrics.map((m) => [m, labels[m]]),
);
options("stage", [
  ["baseline", "Baseline"],
  ...Array.from(
    new Set(
      D.trials.filter((t) => t.stage === "final").map((t) => t.threshold),
    ),
  ).map((t) => [String(t), `Final τ=${t}`]),
]);
function trials() {
  const metric = el("metric").value,
    stage = el("stage").value;
  const rows = D.trials.filter((t) =>
    stage === "baseline"
      ? t.stage === "baseline"
      : t.stage === "final" && String(t.threshold) === stage,
  );
  const sorted = [...rows].sort(
    (a, b) =>
      (b[metric] ?? -Infinity) - (a[metric] ?? -Infinity) ||
      b.accuracy - a.accuracy ||
      b.macro_f1 - a.macro_f1 ||
      a.c1 - b.c1 ||
      a.c2 - b.c2,
  );
  el("winner").textContent =
    `Найвище значення ${labels[metric]} у цій групі: ${sorted[0]?.trial_id ?? "—"}`;
  table(
    "trials",
    ["Кандидат", "c1", "c2", ...D.metrics.map((m) => labels[m])],
    sorted.map((t) => [t.trial_id, t.c1, t.c2, ...D.metrics.map((m) => t[m])]),
  );
  const c1 = [...new Set(rows.map((t) => t.c1))].sort((a, b) => a - b),
    c2 = [...new Set(rows.map((t) => t.c2))].sort((a, b) => a - b);
  const t = document.createElement("table");
  el("grid").replaceChildren(t);
  const tr = t.insertRow();
  ["c1 ↓ / c2 →", ...c2].forEach((v) => {
    const c = tr.insertCell();
    c.textContent = fmt(v);
  });
  const values = rows.map((t) => t[metric]).filter((v) => v !== null);
  const lo = Math.min(...values),
    hi = Math.max(...values);
  c1.forEach((a) => {
    const r = t.insertRow();
    r.insertCell().textContent = fmt(a);
    c2.forEach((b) => {
      const c = r.insertCell(),
        item = rows.find((t) => t.c1 === a && t.c2 === b),
        v = item?.[metric];
      c.textContent = fmt(v);
      if (v !== null && v !== undefined)
        c.style.backgroundColor = `rgba(33,122,114,${0.08 + (0.6 * (v - lo)) / (hi - lo || 1)})`;
      c.title = item?.trial_id ?? "";
    });
  });
}
options(
  "model",
  Object.keys(D.models).map((k) => [k, k]),
);
function model() {
  const v = D.models[el("model").value];
  table(
    "tags",
    ["Тег", "Support", "Precision", "Recall", "F1"],
    D.inventory.map((tag) => [
      tag,
      v.per_tag[tag].support,
      v.per_tag[tag].precision,
      v.per_tag[tag].recall,
      v.per_tag[tag].f1,
    ]),
  );
  table(
    "matrix",
    ["Gold ↓ / прогноз →", ...D.inventory],
    v.confusion_matrix.map((row, i) => [
      D.inventory[i],
      ...row.map((n) =>
        el("normalization").value === "rate"
          ? row.reduce((a, b) => a + b, 0)
            ? n / row.reduce((a, b) => a + b, 0)
            : null
          : n,
      ),
    ]),
  );
  const cells = el("matrix").tBodies[0].rows;
  [...cells].forEach((r, i) =>
    [...r.cells].slice(1).forEach((c, j) => {
      const n = v.confusion_matrix[i][j],
        sum = v.confusion_matrix[i].reduce((a, b) => a + b, 0);
      c.style.backgroundColor = `rgba(${i === j ? "33,122,114" : "187,102,44"},${sum ? 0.05 + (0.65 * n) / sum : 0})`;
    }),
  );
}
options(
  "calibration",
  Object.keys(D.calibration).map((k) => [k, k]),
);
options("tag", [["overall", "Усі теги"], ...D.inventory.map((k) => [k, k])]);
function calibration() {
  const c = D.calibration[el("calibration").value],
    g = c.groups[el("tag").value],
    z = Number(el("zoom").value);
  svgChart(
    "reliability",
    g.bins.map((b) => ({
      x: b.mean_confidence,
      y: b.accuracy,
      n: b.count,
      tip: `Діапазон ${b.lower}–${b.upper}\nПравильно ${b.correct} із ${b.count}${b.limited_support ? "\nОбмежена підтримка" : ""}`,
    })),
    "Впевненість",
    "Правильність",
    z,
    0,
    true,
  );
  svgChart(
    "histogram",
    g.bins.map((b) => ({
      x: (b.lower + b.upper) / 2,
      y: g.count ? b.count / g.count : 0,
      n: b.count,
      tip: `Діапазон ${b.lower}–${b.upper}\nТокенів ${b.count}`,
    })),
    "Впевненість",
    "Частка токенів",
    z,
    0,
    false,
    true,
  );
  svgChart(
    "coverage",
    g.curve.map((p) => ({
      x: p.coverage,
      y: p.precision,
      n: p.count,
      tip: `Поріг ≥ ${p.threshold}\nПравильно ${p.correct} із ${p.count}`,
    })),
    "Збережена частка",
    "Precision",
  );
  table(
    "bins",
    [
      "Від",
      "До",
      "Кількість",
      "Правильно",
      "Середня впевненість",
      "Правильність",
      "Підтримка",
    ],
    g.bins.map((b) => [
      b.lower,
      b.upper,
      b.count,
      b.correct,
      b.mean_confidence,
      b.accuracy,
      b.limited_support ? "Обмежена" : "≥30",
    ]),
  );
  const chosen = new Set([
    0,
    0.7,
    0.9,
    0.95,
    0.98,
    1,
    ...D.trials.filter((t) => t.threshold !== null).map((t) => t.threshold),
  ]);
  table(
    "thresholds",
    [
      "Поріг",
      "Токенів тегу",
      "Precision тегу",
      "Coverage тегу",
      "Речень",
      "Токенів у реченнях",
      "Accuracy у реченнях",
      "Повністю правильних речень",
    ],
    c.sentence_curve
      .filter((s) => chosen.has(s.threshold))
      .map((s) => {
        const p = g.curve.find((p) => p.threshold === s.threshold);
        return [
          s.threshold,
          p.count,
          p.precision,
          p.coverage,
          s.sentences,
          s.tokens,
          s.accuracy,
          s.fully_correct_sentences,
        ];
      }),
  );
}
["metric", "stage"].forEach((id) => (el(id).onchange = trials));
["model", "normalization"].forEach((id) => (el(id).onchange = model));
["calibration", "tag", "zoom"].forEach((id) => (el(id).onchange = calibration));
trials();
model();
calibration();
