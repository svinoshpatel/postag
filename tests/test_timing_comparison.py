"""Offline sampling/arithmetic and fresh inference timing-boundary checks."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from crf import timing_worker as worker
from crf.flair_wire import WireSentence
from crf.timing_comparison import benchmark, select_sample, summarize


def test_crf_confidence_uses_selected_tag_not_maximum() -> None:
    class FakeCRF:
        def predict(self, payload: Any) -> Any:
            return [["NOUN", "VERB"]]

        def predict_marginals(self, payload: Any) -> Any:
            return [[{"NOUN": 0.4, "ADJ": 0.6}, {"VERB": 0.8, "NOUN": 0.2}]]

    assert worker.crf_prediction(FakeCRF(), [[]], True) == (
        [["NOUN", "VERB"]],
        [[0.4, 0.8]],
    )
    assert worker.crf_prediction(FakeCRF(), [[]], False) == ([["NOUN", "VERB"]], [])


def test_label_only_does_not_request_marginals() -> None:
    class LabelsOnly:
        def predict(self, payload: Any) -> Any:
            return [["NOUN"]]

    assert worker.crf_prediction(LabelsOnly(), [[]], False) == ([["NOUN"]], [])


def test_missing_selected_marginal_fails() -> None:
    class InvalidCRF:
        def predict(self, payload: Any) -> Any:
            return [["NOUN"]]

        def predict_marginals(self, payload: Any) -> Any:
            return [[{"ADJ": 1.0}]]

    with pytest.raises(KeyError):
        worker.crf_prediction(InvalidCRF(), [[]], True)


def test_length_balanced_sampling_is_fixed_and_keeps_extrema() -> None:
    sentences = tuple(
        WireSentence(f"{i:064x}", i, tuple(range(1, i + 1)), ("а",) * i, ("а",) * i)
        for i in range(1, 301)
    )
    sample = select_sample(sentences, 42)
    assert len(sample) == len({s.sentence_id for s in sample}) == 96
    assert sample == select_sample(sentences, 42)
    assert sample != select_sample(sentences, 43)
    for low, high in [(1, 100), (101, 200), (201, 300)]:
        group = [s for s in sample if low <= len(s.token_ids) <= high]
        assert len(group) == 32
        assert min(len(s.token_ids) for s in group) == low
        assert max(len(s.token_ids) for s in group) == high
    with pytest.raises(ValueError):
        select_sample(sentences[:95], 42)


def test_known_latency_quantile_and_pooled_throughput() -> None:
    result = summarize(
        [{"duration_ns": i * 1_000_000, "tokens": i} for i in range(1, 21)]
    )
    assert result["median_ms"] == 10.5
    assert result["p95_ms"] == pytest.approx(19.05)
    assert result["tokens_per_second"] == pytest.approx(1000)
    assert result["tokens"] == 210 and result["requests"] == 20
    assert summarize([{"duration_ns": 1_000_000, "tokens": 1}])["p95_ms"] == 1


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"duration_ns": 0, "tokens": 1}],
        [{"duration_ns": -1, "tokens": 1}],
        [{"duration_ns": True, "tokens": 1}],
        [{"duration_ns": 1, "tokens": 0}],
    ],
)
def test_invalid_measurements_rejected(rows: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        summarize(rows)


def test_seed_and_output_refused_before_loading(tmp_path: Path) -> None:
    existing = tmp_path / "reports/comparison-keep"
    existing.mkdir(parents=True)
    with pytest.raises(ValueError, match="fresh"):
        benchmark(tmp_path, existing)
    with pytest.raises(ValueError, match="seed"):
        benchmark(tmp_path, tmp_path / "reports/comparison-new", 43)


@pytest.mark.parametrize("confidence", [False, True])
def test_worker_measures_fresh_inputs_and_excludes_warmups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, confidence: bool
) -> None:
    import gc

    inputs = [
        WireSentence(f"{i:064x}", i, (1, 2), ("Кіт", "спить"), ("Кіт", "спить"))
        for i in range(1, 4)
    ]
    (tmp_path / "sample.jsonl").write_text(
        "".join(json.dumps(s.to_dict()) + "\n" for s in inputs), encoding="utf-8"
    )
    (tmp_path / "protocol.json").write_text(
        json.dumps(
            {
                "flair_model_path": "unused",
                "confidence_mode": "tags_and_scores" if confidence else "tags_only",
            }
        ),
        encoding="utf-8",
    )
    prepared = []

    def sentence_type(forms: list[str], use_tokenizer: bool) -> Any:
        assert use_tokenizer is False
        tokens = [
            SimpleNamespace(
                text=form,
                get_label=lambda label: SimpleNamespace(value="NOUN", score=0.75),
            )
            for form in forms
        ]
        prepared.append(tokens)
        return tokens

    calls = []

    class FakeModel:
        label_type = "upos"

        def predict(self, payload: Any, **kwargs: Any) -> None:
            assert kwargs["embedding_storage_mode"] == "none"
            calls.append(payload)

    monkeypatch.setattr(
        worker, "load_runtime", lambda model, seed: (FakeModel(), sentence_type, None)
    )
    original_import = worker.importlib.import_module

    def fake_import(name: str) -> Any:
        return (
            SimpleNamespace()
            if name in {"torch", "flair.models"}
            else original_import(name)
        )

    monkeypatch.setattr(worker.importlib, "import_module", fake_import)
    monkeypatch.setattr(gc, "collect", lambda: 0)
    worker.run_worker("flair", tmp_path, tmp_path, 0, 42)
    report = json.loads((tmp_path / "flair-0.json").read_text())
    assert len(report["requests"]) == 8  # 3 singles + 1 batch, for each of two modes
    assert len(calls) == 12  # four excluded warm-ups
    assert all(a is not b for i, a in enumerate(prepared) for b in prepared[i + 1 :])
    for mode in ["prepared", "from_tokens"]:
        for size in [1, 16]:
            rows = [
                r
                for r in report["requests"]
                if r["mode"] == mode and r["batch_size"] == size
            ]
            assert sum(r["tokens"] for r in rows) == 6
