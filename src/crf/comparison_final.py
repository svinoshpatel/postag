"""Archive requested HTML documentation and synthesize the frozen comparison."""

import hashlib
import html
import json
import shutil
from pathlib import Path
from typing import Any, cast


def verified_report(directory: Path) -> dict[str, Any]:
    report = json.loads((directory / "completion.json").read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        raise ValueError("incomplete source report")
    for name, digest in report["outputs"].items():
        path = (directory / name).resolve()
        if (
            path.parent != directory.resolve()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("source report checksum mismatch")
    return cast(dict[str, Any], report)


def write_final(root: Path, quality: Path, timing: Path, output: Path) -> Path:
    root, quality, timing, output = (
        p.resolve() for p in (root, quality, timing, output)
    )
    if not output.is_relative_to(root / "docs/reports") or output.exists():
        raise ValueError("final documentation needs a fresh docs/reports directory")
    verified_report(quality)
    verified_report(timing)
    old = root / "reports/comparison-inference-time-20261123"
    verified_report(old)
    metrics = json.loads((quality / "metrics.json").read_text())
    comparison = json.loads((quality / "comparison.json").read_text())
    summary = json.loads((timing / "summary.json").read_text())
    if summary.get("confidence_mode") != "tags_and_scores":
        raise ValueError("primary timing must include CRF marginals and Flair scores")
    a, b = (metrics["models"][key] for key in ("crf", "flair"))
    time_rows = []
    for setting in summary["settings"]:
        for kind, row in setting["models"].items():
            time_rows.append(
                f"| {setting['mode']} | {setting['batch_size']} | {kind} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} | {row['tokens_per_second']:,.1f} |"
            )
    primary = next(
        s
        for s in summary["settings"]
        if s["mode"] == "from_tokens" and s["batch_size"] == 1
    )
    ratio = (
        primary["models"]["crf"]["tokens_per_second"]
        / primary["models"]["flair"]["tokens_per_second"]
    )
    ci = comparison["bootstrap"]
    document = f"""# Порівняння українських POS-тегерів CRF і Flair

Дата: 23 листопада 2026 року. Підсумковий звіт за погодженим обсягом: якість тегування та CPU-швидкодія. Ручний аудит анотацій відкладено за рішенням користувача; його не виконували.

## Основний результат

Flair краще відтворює незмінену розмітку UD Ukrainian-IU. CRF має вищу пропускну здатність у виміряному CPU-режимі «теги + оцінки впевненості». Це практичний компроміс якості, затримки та ресурсів між двома готовими системами, а не контрольований висновок про перевагу архітектури за однакових навчальних умов.

## Моделі та дані

CRF: run f6a1051790d049d2abae160dc882489e, вибраний final_000_001. Flair: lang-uk/flair-uk-pos, revision ae81f190427c6b667a1c6ea86353349f971d50e6. Ідентичності моделей і контрольні суми наведено у збережених completion.json та manifest.json.

Якість оцінено на тих самих 898 реченнях / 17 217 токенах незміненого test_gold.conllu, snapshot UD bcb3e6bd53a68cf1c680528ee86f0f6102d5085e. Межі й порядок токенів збережені. Для зіставлення ADP, CCONJ, SCONJ і PART об’єднано у FUNC: спільна задача має 14 категорій. Native Flair має 17 категорій; CRF не розрізняє чотири складові FUNC.

## Якість щодо еталона

| Показник | CRF | Flair |
|---|---:|---:|
| Accuracy | {100 * a["accuracy"]:.4f}% | {100 * b["accuracy"]:.4f}% |
| Macro-F1, 14 категорій | {100 * a["macro_f1"]:.4f}% | {100 * b["macro_f1"]:.4f}% |
| Розбіжностей з UD | {a["token_count"] - a["correct_token_count"]} | {b["token_count"] - b["correct_token_count"]} |
| Accuracy на спільних OOV | {100 * a["oov"]["accuracy"]:.4f}% | {100 * b["oov"]["accuracy"]:.4f}% |
| Accuracy без еталонних PUNCT | {100 * a["non_punctuation"]["accuracy"]:.4f}% | {100 * b["non_punctuation"]["accuracy"]:.4f}% |

Flair − CRF: {comparison["accuracy_difference_pp"]:+.4f} відсоткового пункту accuracy. 95% парний bootstrap-інтервал: [{ci["lower_pp"]:+.4f}; {ci["upper_pp"]:+.4f}] в. п. Використано 95 документів, 2000 PCG64 повторів, seed 42, лінійну інтерполяцію процентилів. Інтервал повністю вище нуля для цього benchmark, але не охоплює помилки еталона, мінливість навчання чи невідомий перетин джерел. OOV визначено щодо train_gold CRF: це не означає, що слова були невідомими Flair.

Обидві моделі збігаються з UD на 16 440 токенах; лише CRF — на 132; лише Flair — на 427. Обидві розходяться з UD однаково на 187, по-різному — на 31. Отже, Flair дає на 295 більше збігів сумарно. Найчастіша двобічна плутанина CRF — NOUN↔ADJ (119), Flair — NOUN↔PROPN (61). Приклади та всі покласові метрики — у quality-intermediate.uk.html.

## Новий бенчмарк: теги та впевненість

Основні часові висновки спираються на новий запуск. CRF обчислює Viterbi-теги, повні маргінальні розподіли та ймовірність саме передбаченого тегу. Flair повертає теги і власні decoder scores. Ця робота включена у таймер. Валідація відповідей, файловий ввід/вивід, звітування та завантаження моделі — поза таймером запиту.

Ці оцінки впевненості мають різний математичний зміст: CRF маргінал враховує всі послідовності тегів; Flair 0.15.1 застосовує softmax до накопичених Viterbi-балів і прикріплює максимум до декодованого тегу. Ні їхня рівність між собою, ні калібрування як реальної частоти правильності не встановлені. Відсутній розрахунок впевненості вручну через порівняння з gold.

96 тих самих речень / {summary["sample_tokens"]} токенів, довжина {summary["sample_min_tokens"]}–{summary["sample_max_tokens"]}; вибірка збалансована за третинами ранжування довжини, включає крайні довжини, seed 42. Це не репрезентативна вибірка production-навантаження. Для кожної моделі — три нові процеси на тій самій машині; порядок CRF/Flair, Flair/CRF, CRF/Flair. CPU, один потік числових бібліотек, одна прогрівальна операція на режим. Усього 1224 виміряних запити, 288 на модель/режим для batch=1 і 18 для batch=16. Останнього мало для надійного production-p95.

prepared виключає побудову CRF-ознак / Sentence Flair; обчислення нових ембедингів залишається всередині. from_tokens включає нормалізацію і підготовку входу. Сирий текст не токенізується в жодному режимі. Кешовані прогнози/ембединги не використовуються.

| Межа таймера | Batch | Модель | Медіана, мс/запит | p95, мс/запит | Токенів/с |
|---|---:|---|---:|---:|---:|
{chr(10).join(time_rows)}

За pooled tokens/seconds у from_tokens, batch=1 CRF має приблизно {ratio:.2f}× вищу пропускну здатність. Це співвідношення сумарних швидкостей, а не частка медіан. Деталі пам’яті, імпортів, verified load та кожного повтору — у timing-confidence-intermediate.uk.html і timing-summary.json. Завантаження відбувалося з неочищеним файловим кешем; RSS включає весь процес і бібліотеки, а не лише ваги. Середовище: {summary["platform"]}; {summary["logical_cpus"]} логічних CPU; Python CRF 3.14.6, Flair 3.12.13. Бренд CPU ОС не дозволила прочитати. Режим живлення та зовнішнє фонове навантаження не контролювалися.

Обидві моделі в новому запуску виявилися швидшими, ніж у попередньому. Це свідчить про варіативність умов між запусками; додавання маргіналів не можна вважати причиною прискорення. Різницю часу між старим і новим запусками не використовуємо як оцінку вартості маргіналів. Основне зіставлення — між моделями всередині нового протоколу.

Попередні приблизно 57× стосувалися іншого workload — CRF без додаткових маргіналів. Старий звіт збережено як timing-tags-only.uk.html для історії; це не основний результат режиму «теги + впевненість».

## Межі висновків і подальше використання

Сумнівні анотації не роблять метрики беззмістовними: вони вимірюють збіг із визначеним benchmark. Водночас цей збіг не тотожний незалежно перевіреній мовній правильності. Не підтверджено твердження, що CRF правильний у 51 із 52 NOUN→PROPN розбіжностей. Еталон не виправляли; перевірку спільних збігів/помилок та сліпе adjudication відкладено.

Flair навчався з development-даними, його публічний журнал показує повторне оцінювання тесту; точний training snapshot і повна embedding-прованенція не встановлені. Це не доказ прямого навчання на тестових тегах, але обмеження незалежної оцінки. Для CRF незалежність джерел UberText теж не доведена; підвибірка обмежена й нерепрезентативна, оптимізатор зупинився на ліміті ітерацій, вихідний run мав незакомічені зміни.

Практичне використання: Flair є сильнішим готовим орієнтиром за збігом з UD; CRF може бути корисним за суворих CPU/latency-обмежень. Вибір залежить від вимог застосунку, а не лише одного числа. Нові покращення слід розробляти на development-даних; переглянутий тест не є свіжою незалежною перевіркою змін, натхненних цими прикладами. Перенавчання не виконувалось, нову метрику вибору моделі не застосовували.

## Артефакти й джерела

- quality-intermediate.uk.html — інтерактивний попередній звіт про якість.
- timing-confidence-intermediate.uk.html — новий основний часовий звіт.
- timing-tags-only.uk.html — збережений попередній бенчмарк без маргіналів CRF.
- quality-metrics.json, quality-comparison.json, timing-summary.json — числові результати.
- manifest.json — SHA-256 копій і посилання на оригінальні runtime-артефакти.
- https://huggingface.co/lang-uk/flair-uk-pos/blob/ae81f190427c6b667a1c6ea86353349f971d50e6/training.log
- https://github.com/flairNLP/flair/blob/v0.15.1/flair/models/sequence_tagger_utils/viterbi.py

Процедури перевірки та відомі обмеження середовища задокументовані в ../../HISTORY.md. Це підсумок виконаного обсягу з явно відкладеним аудитом, а не твердження про завершену ручну перевірку корпусу.
"""
    output.mkdir(parents=True, exist_ok=False)
    copies = {
        "quality-intermediate.uk.html": quality / "comparison.uk.html",
        "timing-confidence-intermediate.uk.html": timing / "timing.uk.html",
        "timing-tags-only.uk.html": old / "timing.uk.html",
        "quality-metrics.json": quality / "metrics.json",
        "quality-comparison.json": quality / "comparison.json",
        "timing-summary.json": timing / "summary.json",
    }
    for name, source in copies.items():
        shutil.copyfile(source, output / name)
    (output / "final.uk.md").write_text(document, encoding="utf-8")
    # Keep the final HTML dependency-free; Markdown source is preserved verbatim.
    body = []
    table = False
    for line in document.splitlines():
        if line.startswith("|"):
            if not table:
                body.append('<div class="scroll"><table>')
                table = True
            cells = [s.strip() for s in line.strip("|").split("|")]
            if not all(set(cell) <= set("-: ") for cell in cells):
                body.append(
                    "<tr>"
                    + "".join("<td>" + html.escape(cell) + "</td>" for cell in cells)
                    + "</tr>"
                )
        else:
            if table:
                body.append("</table></div>")
                table = False
            if line.startswith("#"):
                level = len(line) - len(line.lstrip("#"))
                body.append(
                    f"<h{level}>" + html.escape(line.lstrip("# ")) + f"</h{level}>"
                )
            elif line:
                body.append("<p>" + html.escape(line) + "</p>")
    links = (
        "<nav>"
        + " · ".join(
            f'<a href="{name}">{name}</a>' for name in copies if name.endswith(".html")
        )
        + "</nav>"
    )
    page = (
        '<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Підсумковий звіт CRF / Flair</title><style>body{font:16px/1.65 system-ui;color:#203344;background:#f6f8fa;max-width:1100px;margin:35px auto;padding:0 22px}h1{line-height:1.2}table{border-collapse:collapse;background:white;width:100%}td{padding:10px;border:1px solid #dce5eb}tr:first-child{font-weight:bold;background:#e7eef5}.scroll{overflow:auto}nav{background:#e7f0f8;padding:15px;overflow-wrap:anywhere}p{overflow-wrap:anywhere}</style>'
        + links
        + "".join(body)
        + "</html>"
    )
    (output / "final.uk.html").write_text(page, encoding="utf-8")
    (output / "README.md").write_text(
        "# CRF–Flair comparison documentation\n\nOpen [final.uk.html](final.uk.html) for the combined Ukrainian report, or [final.uk.md](final.uk.md) for its editable source. Intermediate HTML copies are standalone and intentionally saved as project documentation at the user’s request. Annotation audit is deferred. Earlier label-only timings remain historical; the primary timing includes CRF marginals. Raw datasets/models are excluded. See [verification history](../../HISTORY.md#crfflair-confidence-timing-and-final-report).\n",
        encoding="utf-8",
    )
    manifest = {
        "quality_source": str(quality.relative_to(root)),
        "timing_source": str(timing.relative_to(root)),
        "historical_timing_source": str(old.relative_to(root)),
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()
        },
        "audit_status": "deferred by user",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return output
