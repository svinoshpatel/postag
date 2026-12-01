"""Standalone Ukrainian report renderer; corpus strings are never HTML code."""

import html
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ReportSentence:
    sentence_id: str
    ordinal: int
    sent_id: str
    text: str
    forms: tuple[str, ...]
    gold_native: tuple[str, ...]
    gold: tuple[str, ...]
    crf: tuple[str, ...]
    flair: tuple[str, ...]
    flair_native: tuple[str, ...]
    crf_scores: tuple[float, ...]
    flair_scores: tuple[float, ...]


def _percent(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.2f}%"


def _matrix(model: dict[str, Any], inventory: list[str]) -> str:
    rows = [
        "<tr><th>Еталон ↓ / прогноз →</th>"
        + "".join(f"<th>{html.escape(tag)}</th>" for tag in inventory)
        + "</tr>"
    ]
    for i, tag in enumerate(inventory):
        cells = "".join(
            f'<td class="{"diag" if i == j else "off" if n else "zero"}">{n}</td>'
            for j, n in enumerate(model["confusion_matrix"][i])
        )
        rows.append(f"<tr><th>{html.escape(tag)}</th>{cells}</tr>")
    return (
        '<div class="scroll"><table class="matrix">' + "".join(rows) + "</table></div>"
    )


def render_report(
    metrics: dict[str, Any],
    comparison: dict[str, Any],
    sentences: list[ReportSentence],
    source: str,
) -> str:
    crf, flair = (metrics["models"][key] for key in ("crf", "flair"))
    inventory = metrics["target_inventory"]
    bootstrap = comparison["bootstrap"]
    interval = "Недоступний: менше двох одиниць ресемплінгу."
    if bootstrap["lower_pp"] is not None:
        interval = f"95% інтервал: <strong>{bootstrap['lower_pp']:+.3f}…{bootstrap['upper_pp']:+.3f} в. п.</strong>"
    categories = comparison["agreement_categories"]
    category_names = {
        "both_match": "Обидві збігаються з еталоном",
        "crf_only": "Лише CRF збігається",
        "flair_only": "Лише Flair збігається",
        "both_same": "Обидві не збігаються: однаковий тег",
        "both_different": "Обидві не збігаються: різні теги",
    }
    category_rows = "".join(
        f"<tr><td>{name}</td><td>{categories[key]:,}</td></tr>"
        for key, name in category_names.items()
    )
    per_tag = []
    for tag in inventory:
        a, b = crf["per_tag"][tag], flair["per_tag"][tag]
        values = "".join(
            f"<td>{_percent(entry[key])}</td>"
            for entry in (a, b)
            for key in ("precision", "recall", "f1")
        )
        per_tag.append(
            f"<tr><th>{html.escape(tag)}</th><td>{a['support']:,}</td>{values}<td>{100 * (b['f1'] - a['f1']):+.2f}</td></tr>"
        )
    diagnostics = "".join(
        f"<tr><td>{label}</td><td>{crf[key]['token_count']:,}</td><td>{_percent(crf[key]['accuracy'])}</td><td>{_percent(flair[key]['accuracy'])}</td></tr>"
        for key, label in (
            ("oov", "OOV відносно train_gold CRF"),
            ("non_punctuation", "Без еталонних PUNCT"),
        )
    )
    pairs = []
    for i, gold in enumerate(inventory):
        for j, pred in enumerate(inventory):
            a, b = crf["confusion_matrix"][i][j], flair["confusion_matrix"][i][j]
            if i != j and a + b:
                pairs.append((a + b, gold, pred, a, b))
    pair_rows = "".join(
        f"<tr><td>{gold} → {pred}</td><td>{a}</td><td>{b}</td></tr>"
        for _, gold, pred, a, b in sorted(pairs, reverse=True)[:20]
    )
    options = '<option value="">Усі теги</option>' + "".join(
        f"<option>{html.escape(tag)}</option>" for tag in inventory
    )
    native_options = '<option value="">Усі теги</option>' + "".join(
        f"<option>{tag}</option>"
        for tag in sorted({t for s in sentences for t in s.flair_native})
    )
    category_options = (
        '<option value="errors">Хоча б одна не збігається</option><option value="all">Усі токени</option>'
        + "".join(
            f'<option value="{key}">{name}</option>'
            for key, name in category_names.items()
        )
    )
    payload = (
        json.dumps(
            {"sentences": [asdict(s) for s in sentences]},
            ensure_ascii=False,
            allow_nan=False,
        )
        .replace("<", "\\u003c")
        .replace("&", "\\u0026")
    )
    assets = Path(__file__).with_name("assets")
    css = (assets / "flair_report.css").read_text(encoding="utf-8")
    js = (assets / "flair_report.js").read_text(encoding="utf-8")
    token_count = crf["token_count"]
    crf_errors, flair_errors = (
        token_count - entry["correct_token_count"] for entry in (crf, flair)
    )
    return f"""<!doctype html>
<html lang="uk"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CRF і Flair — порівняння на UD Ukrainian-IU</title><style>{css}</style></head>
<body><main>
<header><p class="eyebrow">UD Ukrainian-IU · незмінений тест · 14 категорій</p>
<h1>CRF і Flair: результати та розбіжності</h1>
<p>{crf["sentence_count"]:,} речень · {token_count:,} токенів · усі прогнози збережено й вирівняно. Результати показують збіг з розміткою UD. Ручний аудит і виправлення еталона ще не проводилися.</p></header>
<section class="cards" aria-label="Підсумки">
<article><h2>CRF</h2><strong>{_percent(crf["accuracy"])}</strong><p>Accuracy · {crf_errors:,} розбіжностей</p><small>Macro-F1: {_percent(crf["macro_f1"])}</small></article>
<article><h2>Flair</h2><strong>{_percent(flair["accuracy"])}</strong><p>Accuracy · {flair_errors:,} розбіжностей</p><small>Macro-F1: {_percent(flair["macro_f1"])}</small></article>
<article><h2>Flair − CRF</h2><strong>{comparison["accuracy_difference_pp"]:+.3f} в. п.</strong><p>Різниця accuracy</p><small>{interval}</small></article></section>
<section class="note"><h2>Як читати порівняння</h2>
<p>ADP, CCONJ, SCONJ і PART об’єднано в <b>FUNC</b> для обох моделей та еталона. Початкові теги Flair збережено окремо. «Збігається» означає відповідність benchmark, а не незалежно підтверджену мовну правильність.</p>
<p>Інтервал отримано парним bootstrap: {bootstrap["unit_count"]} {"документів" if bootstrap["unit_type"] == "document" else "речень"}, {bootstrap["resamples"]:,} повторів, seed {bootstrap["seed"]}. Він описує невизначеність через вибірку, а не можливі помилки розмітки чи мінливість навчання.</p>
<p>Моделі мають різні історії навчання. Flair навчався з development-даними, а його журнал показує повторні оцінювання тесту. Точна версія навчального корпусу та незалежність усіх джерел не підтверджені; це стосується і джерел UberText для CRF. Це порівняння готових систем, а не контрольований експеримент з однаковими навчальними даними. <a href="https://huggingface.co/lang-uk/flair-uk-pos/blob/ae81f190427c6b667a1c6ea86353349f971d50e6/training.log">Журнал Flair</a>.</p>
<p>Маркери помилок — діагностика завершеного тесту. Не використовуйте ці приклади для підбору налаштувань із повторним звітуванням на тому самому тесті. Швидкодію в цьому звіті не вимірювали.</p></section>
<section><h2>Де моделі погоджуються з еталоном</h2><div class="scroll"><table><thead><tr><th>Категорія</th><th>Токенів</th></tr></thead><tbody>{category_rows}</tbody></table></div></section>
<details class="panel"><summary>Метрики за тегами та діагностичними підвибірками</summary>
<p>P — precision, R — recall, F1 — F1-score. Macro-F1 враховує всі 14 категорій однаково, включно з рідкісними; підтримка показує кількість еталонних токенів.</p>
<div class="scroll"><table><thead><tr><th>Тег</th><th>Підтримка</th><th>CRF P</th><th>CRF R</th><th>CRF F1</th><th>Flair P</th><th>Flair R</th><th>Flair F1</th><th>Δ F1, в. п.</th></tr></thead><tbody>{"".join(per_tag)}</tbody></table></div>
<h3>Однакові діагностичні підвибірки</h3><p>OOV визначено лише за train_gold CRF. Це не твердження, що ці слова були невідомі Flair.</p>
<div class="scroll"><table><thead><tr><th>Підвибірка</th><th>Токенів</th><th>CRF accuracy</th><th>Flair accuracy</th></tr></thead><tbody>{diagnostics}</tbody></table></div></details>
<details class="panel"><summary>Матриці та найчастіші пари розбіжностей</summary><h3>CRF</h3>{_matrix(crf, inventory)}<h3>Flair</h3>{_matrix(flair, inventory)}
<h3>20 найчастіших пар за сумою розбіжностей двох моделей</h3><div class="scroll"><table><thead><tr><th>Еталон → прогноз</th><th>CRF</th><th>Flair</th></tr></thead><tbody>{pair_rows}</tbody></table></div></details>
<section><h2>Перегляд токенів у контексті</h2>
<p>За замовчуванням показано об’єднання розбіжностей обох моделей. Виберіть «Усі токени» або «Обидві збігаються», щоб переглянути й збіги. Бал Flair і маргінал CRF мають різну природу та не є однаково відкаліброваними оцінками правильності.</p>
<form id="filters"><label>Категорія<select id="category">{category_options}</select></label>
<label>Еталон<select id="gold">{options}</select></label><label>CRF<select id="crf">{options}</select></label><label>Flair (14)<select id="flair">{options}</select></label><label>Flair (початковий)<select id="native">{native_options}</select></label>
<label class="search">Слово, речення або ID<input id="query" type="search" placeholder="Наприклад: Мілоська"></label><button type="reset">Скинути</button></form>
<p id="count" role="status" aria-live="polite"></p>
<div class="scroll"><table class="examples"><thead><tr><th>Токен / контекст</th><th>Еталон</th><th>CRF</th><th>Flair</th><th>Категорія</th></tr></thead><tbody id="rows"></tbody></table></div>
<nav class="pagination" aria-label="Сторінки"><button id="prev" type="button">← Назад</button><span id="page"></span><button id="next" type="button">Далі →</button></nav>
<noscript>Для фільтрації потрібен JavaScript. Підсумки та таблиці метрик доступні без нього; повні токени також збережені у tokens.jsonl.</noscript></section>
<footer><p>Джерело прогнозів: <code>{html.escape(source)}</code>. Числові результати: metrics.json, comparison.json; усі токени: tokens.jsonl; цілісність файлів: completion.json. Звіт працює локально без зовнішніх бібліотек.</p></footer>
</main><script id="report-data" type="application/json">{payload}</script><script>{js}</script></body></html>"""
