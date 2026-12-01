"use strict";
(() => {
  const data = JSON.parse(document.getElementById("report-data").textContent);
  const names = {
    both_match: "Обидві збігаються", crf_only: "Лише CRF збігається",
    flair_only: "Лише Flair збігається", both_same: "Обидві не збігаються: однаково",
    both_different: "Обидві не збігаються: по-різному"
  };
  const category = (g, c, f) => c === g && f === g ? "both_match" : c === g ? "crf_only" : f === g ? "flair_only" : c === f ? "both_same" : "both_different";
  const entries = [];
  for (const s of data.sentences) {
    s.search = `${s.sent_id} ${s.sentence_id} ${s.text}`.toLocaleLowerCase("uk");
    s.forms.forEach((form, i) => entries.push({s, i, category: category(s.gold[i], s.crf[i], s.flair[i])}));
  }
  const el = id => document.getElementById(id);
  const controlNames = ["category", "gold", "crf", "flair", "native", "query"];
  let selected = [], page = 0;
  const size = 50;
  function node(tag, text, className) {
    const result = document.createElement(tag);
    if (text !== undefined) result.textContent = text;
    if (className) result.className = className;
    return result;
  }
  function tagCell(label, reference, extra, score) {
    const td = node("td");
    td.append(node("span", label, `tag ${label === reference ? "match" : "mismatch"}`));
    if (extra) td.append(node("small", extra, "score"));
    if (score !== undefined) td.append(node("small", score, "score"));
    return td;
  }
  function render() {
    const pages = Math.max(1, Math.ceil(selected.length / size));
    page = Math.max(0, Math.min(page, pages - 1));
    const body = el("rows");
    body.replaceChildren();
    for (const entry of selected.slice(page * size, (page + 1) * size)) {
      const {s, i} = entry;
      const tr = node("tr");
      tr.dataset.category = entry.category;
      const context = node("td");
      context.append(node("strong", s.forms[i], "token"));
      context.append(node("small", `${s.sent_id || s.sentence_id} · речення ${s.ordinal} · токен ${i + 1}`, "token-id"));
      const window = node("div", undefined, "context");
      if (i > 8) window.append(document.createTextNode("… "));
      for (let j = Math.max(0, i - 8); j < Math.min(s.forms.length, i + 9); j++) {
        if (j === i) window.append(node("mark", s.forms[j]));
        else window.append(document.createTextNode(s.forms[j]));
        window.append(document.createTextNode(" "));
      }
      if (i + 9 < s.forms.length) window.append(document.createTextNode("…"));
      context.append(window);
      const details = node("details");
      details.append(node("summary", "Оригінал речення"), node("p", s.text, "original"));
      context.append(details);
      tr.append(context);
      tr.append(tagCell(s.gold[i], s.gold[i], s.gold_native[i] !== s.gold[i] ? `UD: ${s.gold_native[i]}` : ""));
      tr.append(tagCell(s.crf[i], s.gold[i], "", `Маргінал CRF: ${(100 * s.crf_scores[i]).toFixed(1)}%`));
      tr.append(tagCell(s.flair[i], s.gold[i], `Початковий: ${s.flair_native[i]}`, `Бал Flair: ${(100 * s.flair_scores[i]).toFixed(1)}%`));
      tr.append(node("td", names[entry.category]));
      body.append(tr);
    }
    el("count").textContent = `Знайдено ${selected.length.toLocaleString("uk")} із ${entries.length.toLocaleString("uk")} токенів`;
    el("page").textContent = `Сторінка ${page + 1} із ${pages}`;
    el("prev").disabled = page === 0;
    el("next").disabled = page + 1 >= pages;
  }
  function filter() {
    const c = el("category").value, gold = el("gold").value, crf = el("crf").value;
    const flair = el("flair").value, native = el("native").value;
    const q = el("query").value.trim().toLocaleLowerCase("uk");
    selected = entries.filter(({s, i, category: k}) =>
      (c === "all" || (c === "errors" ? k !== "both_match" : k === c)) &&
      (!gold || s.gold[i] === gold) && (!crf || s.crf[i] === crf) &&
      (!flair || s.flair[i] === flair) && (!native || s.flair_native[i] === native) &&
      (!q || s.forms[i].toLocaleLowerCase("uk").includes(q) || s.search.includes(q)));
    page = 0;
    render();
  }
  controlNames.forEach(id => el(id).addEventListener(id === "query" ? "input" : "change", filter));
  el("filters").addEventListener("submit", event => event.preventDefault());
  el("filters").addEventListener("reset", () => setTimeout(filter, 0));
  el("prev").addEventListener("click", () => { page--; render(); });
  el("next").addEventListener("click", () => { page++; render(); });
  filter();
})();
