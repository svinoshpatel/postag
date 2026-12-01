"""Freeze, execute and summarize fresh-process CPU timing trials."""

import html
import json
import logging
import math
import os
import platform
import random
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from crf.external_flair import FLAIR_REVISION
from crf.flair_comparison import prepare
from crf.flair_wire import WireSentence
from crf.flair_worker import sha256
from crf.utils.serialization import jsonl_bytes

logger = logging.getLogger(__name__)


def select_sample(
    sentences: tuple[WireSentence, ...], seed: int
) -> tuple[WireSentence, ...]:
    if len(sentences) < 96:
        raise ValueError("timing protocol needs at least 96 sentences")
    ordered = sorted(sentences, key=lambda s: (len(s.token_ids), s.sentence_ordinal))
    groups = [
        ordered[i * len(ordered) // 3 : (i + 1) * len(ordered) // 3] for i in range(3)
    ]
    rng = random.Random(seed)
    chosen = [
        s
        for group in groups
        for s in (group[0], group[-1], *rng.sample(group[1:-1], 30))
    ]
    return tuple(sorted(chosen, key=lambda s: s.sentence_ordinal))


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows or any(
        type(r["duration_ns"]) is not int or r["duration_ns"] <= 0 or r["tokens"] <= 0
        for r in rows
    ):
        raise ValueError("invalid or empty timing measurements")
    ms = sorted(r["duration_ns"] / 1e6 for r in rows)
    h = (len(ms) - 1) * 0.95
    p95 = ms[math.floor(h)] + (ms[math.ceil(h)] - ms[math.floor(h)]) * (
        h - math.floor(h)
    )
    seconds = sum(r["duration_ns"] for r in rows) / 1e9
    tokens = sum(r["tokens"] for r in rows)
    return {
        "requests": len(rows),
        "tokens": tokens,
        "measured_seconds": seconds,
        "median_ms": statistics.median(ms),
        "p95_ms": p95,
        "tokens_per_second": tokens / seconds,
    }


def render(summary: dict[str, Any]) -> str:
    lines = []
    for setting in summary["settings"]:
        a, b = setting["models"]["crf"], setting["models"]["flair"]
        for model, entry in (("CRF", a), ("Flair", b)):
            lines.append(
                f"<tr><td>{setting['mode']}</td><td>{setting['batch_size']}</td><td>{model}</td><td>{entry['requests']}</td><td>{entry['median_ms']:.3f}</td><td>{entry['p95_ms']:.3f}</td><td>{entry['tokens_per_second']:,.0f}</td></tr>"
            )
    memory = []
    for model in ("crf", "flair"):
        trials = [r for r in summary["trials"] if r["model"] == model]
        memory.append(
            f"<tr><td>{model}</td><td>{statistics.median(r['verified_load_seconds'] for r in trials):.3f}</td><td>{statistics.median(r['import_seconds'] for r in trials):.3f}</td><td>{statistics.median(r['rss_loaded_bytes'] for r in trials) / 2**20:.1f}</td><td>{max(r['peak_process_rss_bytes'] for r in trials) / 2**20:.1f}</td></tr>"
        )
    lengths = []
    for row in summary["length_diagnostics"]:
        lengths.append(
            f"<tr><td>{row['mode']}</td><td>{row['model']}</td><td>{row['length_bucket']}</td><td>{row['requests']}</td><td>{row['median_ms']:.3f}</td><td>{row['p95_ms']:.3f}</td></tr>"
        )
    score_description = (
        "CRF обчислює теги та маргінальні ймовірності передбачених тегів; Flair повертає теги та стандартні бали свого декодера. Обидва обчислення включено в таймер. Бали Flair — softmax накопичених Viterbi-балів, а не forward-backward маргінали CRF. Числа не є математично тотожними чи однаково відкаліброваними."
        if summary.get("confidence_mode") == "tags_and_scores"
        else "CRF повертає теги без додаткових маргіналів; Flair API також обчислює власні бали. Це режим тегування, а не однаково відкалібровані сервіси впевненості."
    )
    return f"""<!doctype html><html lang="uk"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CRF / Flair — швидкодія CPU</title><style>body{{max-width:1100px;margin:35px auto;padding:0 20px;color:#203344;background:#f5f8fa;font:16px/1.6 system-ui}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:10px;border-bottom:1px solid #d7e0e8;text-align:left}}th{{background:#e8eef4}}.scroll{{overflow:auto}}h1{{line-height:1.2}}.note{{background:#e7f0f8;padding:20px;border-radius:8px}}code{{overflow-wrap:anywhere}}</style>
<h1>CRF і Flair: швидкодія на CPU</h1><p>Одна машина, один потік числових бібліотек, три окремі процеси для кожної моделі. Усі запити виконували нове висновування.</p>
<div class="note"><b>Межі вимірювання</b><p>prepared: підготовка ознак CRF / створення Sentence Flair поза таймером; обчислення ембедингів Flair завжди всередині. from_tokens: нормалізація та підготовка входу також усередині. Токенізацію сирого тексту, перевірку відповідей, файловий ввід/вивід і створення звіту не вимірювали.</p><p>{score_description}</p><p>96 речень, збалансованих за довжиною; діапазон {summary["sample_min_tokens"]}–{summary["sample_max_tokens"]} токенів, разом {summary["sample_tokens"]:,} токенів. Це не випадкова репрезентативна оцінка швидкості всього тесту. Для batch=16 лише 18 виміряних запитів: p95 орієнтовний. Порівнюйте затримку тільки за однакового розміру пакета.</p></div>
<h2>Прогріте висновування</h2><p>Мілісекунди на запит; пропускна здатність — усі токени / сумарний виміряний час. p95 — лінійний квантиль 95%.</p><div class="scroll"><table><tr><th>Межа</th><th>Пакет</th><th>Модель</th><th>Запитів</th><th>Медіана, мс</th><th>p95, мс</th><th>Токенів/с</th></tr>{"".join(lines)}</table></div>
<h2>Завантаження та пам’ять процесу</h2><p>Медіана трьох завантажень після імпорту бібліотек, із перевірками власного loader. Системний файловий кеш не очищали: це не холодний запуск з диска. RSS охоплює бібліотеки, модель і вхідні дані; high-water — максимум процесу, не лише розмір ваг.</p><div class="scroll"><table><tr><th>Модель</th><th>Loader, с</th><th>Імпорти, с</th><th>RSS після load, MiB</th><th>Максимум процесу, MiB</th></tr>{"".join(memory)}</table></div>
<h2>Затримка за довжиною, batch=1</h2><div class="scroll"><table><tr><th>Межа</th><th>Модель</th><th>Токенів у реченні</th><th>Запитів</th><th>Медіана, мс</th><th>p95, мс</th></tr>{"".join(lengths)}</table></div>
<h2>Відтворюваність і обмеження</h2><p>seed=42; одна прогрівальна операція перед кожним режимом; порядок моделей CRF/Flair, Flair/CRF, CRF/Flair. Порядок чотирьох режимів перемішано однаково для обох моделей у межах повтору. Фонове навантаження й енергорежим ОС не контролювали. Версії Python відрізняються через несумісні залежності. Аудит еталонних тегів відкладено; вони не використовуються в цьому бенчмарку.</p><p>Середовище: {html.escape(summary["platform"])}; CPU: {html.escape(summary["processor"])}; логічних CPU: {summary["logical_cpus"]}. Бренд CPU через sysctl недоступний через обмеження ОС.</p><p>Повні вимірювання: requests.jsonl; повтори та середовище: worker JSON; результати: summary.json; контрольні суми: completion.json. pyinfer не додавався: стандартний perf_counter_ns дає потрібні явні межі й свіжі об’єкти Flair без зміни середовищ.</p></html>"""


def benchmark(
    root: Path, output: Path, seed: int = 42, confidence: bool = False
) -> Path:
    root, output = root.resolve(), output.resolve()
    if seed != 42 or type(seed) is not int:
        raise ValueError("benchmark protocol fixes seed 42")
    if (
        output.parent != (root / "reports").resolve()
        or not output.name.startswith("comparison-")
        or output.exists()
    ):
        raise ValueError("output must be a fresh comparison directory")
    prepared = prepare(root, "f6a1051790d049d2abae160dc882489e")
    sample = select_sample(prepared.sentences, seed)
    ref = prepared.experiment.selection.final
    names = (
        "src/crf/timing_worker.py",
        "src/crf/timing_comparison.py",
        "scripts/timing_worker.py",
        "scripts/benchmark_inference.py",
        "src/crf/external_flair.py",
        "src/crf/flair_wire.py",
        "src/crf/data/normalization.py",
        "src/crf/features/surface.py",
        "tools/flair/uv.lock",
        "uv.lock",
    )
    tracked = dict(prepared.bound_files)
    tracked.update({name: sha256(root / name) for name in names})
    flair_path = f"models/external/flair/{FLAIR_REVISION}/pytorch_model.bin"
    tracked[flair_path] = sha256(root / flair_path)
    output.mkdir(parents=True, exist_ok=False)
    protocol: dict[str, Any] = {
        "confidence_mode": "tags_and_scores" if confidence else "tags_only",
        "seed": seed,
        "trials": 3,
        "batch_sizes": [1, 16],
        "modes": ["prepared", "from_tokens"],
        "warmup_requests_per_setting": 1,
        "threads": 1,
        "crf_model_ref": ref.to_dict(),
        "crf_model_path": f"models/{prepared.experiment.run_id}/candidates/{ref.candidate_id}",
        "flair_model_path": flair_path,
        "created_at": datetime.now(UTC).isoformat(),
        "sample_policy": "32 per length-ranked third, extrema plus 30 seeded interior samples; not corpus representative",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "sample.jsonl").open("xb") as stream:
        for item in sample:
            stream.write(jsonl_bytes(item.to_dict()))
    input_sha, protocol_sha = (
        sha256(output / "sample.jsonl"),
        sha256(output / "protocol.json"),
    )
    environment = os.environ.copy()
    cache = root / "tools/flair/.cache"
    environment.update(
        {
            "PYTHONPATH": str(root / "src"),
            "FLAIR_DEVICE": "cpu",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HOME": str(cache / "huggingface"),
            "FLAIR_CACHE_ROOT": str(cache / "flair"),
            "XDG_CACHE_HOME": str(cache),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
        }
    )
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    reports = []
    for trial in range(3):
        for kind in ("crf", "flair") if trial % 2 == 0 else ("flair", "crf"):
            logger.info("Timing %s trial %d/3", kind, trial + 1)
            interpreter = (
                Path(sys.executable)
                if kind == "crf"
                else root / "tools/flair/.venv/bin/python"
            )
            with (output / f"{kind}-{trial}.log").open("x", encoding="utf-8") as log:
                subprocess.run(
                    [
                        str(interpreter),
                        str(root / "scripts/timing_worker.py"),
                        "--model",
                        kind,
                        "--directory",
                        str(output),
                        "--trial",
                        str(trial),
                        "--seed",
                        str(seed),
                    ],
                    cwd=root,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            report = json.loads((output / f"{kind}-{trial}.json").read_text())
            if (
                report["status"] != "complete"
                or report["model"] != kind
                or report["trial"] != trial
                or report["seed"] != seed
                or report["sample_sha256"] != input_sha
                or report["protocol_sha256"] != protocol_sha
                or report["confidence_mode"] != protocol["confidence_mode"]
            ):
                raise ValueError("worker identity/configuration mismatch")
            for mode in protocol["modes"]:
                for size in protocol["batch_sizes"]:
                    rows = [
                        r
                        for r in report["requests"]
                        if r["mode"] == mode and r["batch_size"] == size
                    ]
                    seen = [sid for row in rows for sid in row["sentence_ids"]]
                    if len(seen) != len(set(seen)) or set(seen) != {
                        s.sentence_id for s in sample
                    }:
                        raise ValueError("benchmark request coverage mismatch")
                    summarize(rows)
            reports.append(report)
    requests = [r for report in reports for r in report["requests"]]
    settings = [
        {
            "mode": mode,
            "batch_size": size,
            "models": {
                kind: summarize(
                    [
                        r
                        for r in requests
                        if r["model"] == kind
                        and r["mode"] == mode
                        and r["batch_size"] == size
                    ]
                )
                for kind in ("crf", "flair")
            },
        }
        for mode in protocol["modes"]
        for size in protocol["batch_sizes"]
    ]
    diagnostics = []
    for mode in protocol["modes"]:
        for kind in ("crf", "flair"):
            for label, low, high in (
                ("1–10", 1, 10),
                ("11–25", 11, 25),
                ("26+", 26, 10**9),
            ):
                rows = [
                    r
                    for r in requests
                    if r["model"] == kind
                    and r["mode"] == mode
                    and r["batch_size"] == 1
                    and low <= r["tokens"] <= high
                ]
                if rows:
                    diagnostics.append(
                        {
                            "model": kind,
                            "mode": mode,
                            "length_bucket": label,
                            **summarize(rows),
                        }
                    )
    summary = {
        "confidence_mode": protocol["confidence_mode"],
        "settings": settings,
        "length_diagnostics": diagnostics,
        "trials": [
            {k: v for k, v in report.items() if k != "requests"} for report in reports
        ],
        "per_trial": [
            {
                "model": report["model"],
                "trial": report["trial"],
                "mode": mode,
                "batch_size": size,
                **summarize(
                    [
                        r
                        for r in report["requests"]
                        if r["mode"] == mode and r["batch_size"] == size
                    ]
                ),
            }
            for report in reports
            for mode in protocol["modes"]
            for size in protocol["batch_sizes"]
        ],
        "sample_tokens": sum(len(s.token_ids) for s in sample),
        "sample_min_tokens": min(len(s.token_ids) for s in sample),
        "sample_max_tokens": max(len(s.token_ids) for s in sample),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": os.cpu_count(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "requests.jsonl").open("x", encoding="utf-8") as stream:
        for row in requests:
            stream.write(json.dumps(row) + "\n")
    (output / "timing.uk.html").write_text(render(summary), encoding="utf-8")
    for name, digest in tracked.items():
        if sha256(root / name) != digest:
            raise ValueError(f"source changed: {name}")
    if (
        sha256(output / "sample.jsonl") != input_sha
        or sha256(output / "protocol.json") != protocol_sha
    ):
        raise ValueError("benchmark inputs changed")
    completion = {
        "status": "complete",
        "source_sha256": tracked,
        "outputs": {p.name: sha256(p) for p in output.iterdir() if p.is_file()},
        "finished_at": datetime.now(UTC).isoformat(),
        "stage": "cpu_timing",
        "annotations_audited": False,
    }
    with (output / "completion.json").open("x", encoding="utf-8") as stream:
        json.dump(completion, stream, indent=2)
        stream.write("\n")
    return output
