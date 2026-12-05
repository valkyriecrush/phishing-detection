import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing import experiments  # noqa: E402


def test_log_run_and_load_history(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "EXPERIMENTS_LOG_PATH", tmp_path / "experiments.jsonl")

    experiments.log_run("run_1", params={"alpha": 1.0}, metrics={"roc_auc": 0.8})
    experiments.log_run("run_2", params={"alpha": 0.5}, metrics={"roc_auc": 0.9})

    history = experiments.load_history()
    assert len(history) == 2
    assert history[0]["run_name"] == "run_1"
    assert history[1]["metrics"]["roc_auc"] == 0.9


def test_best_run_picks_highest_metric(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "EXPERIMENTS_LOG_PATH", tmp_path / "experiments.jsonl")

    experiments.log_run("run_1", params={}, metrics={"roc_auc": 0.8})
    experiments.log_run("run_2", params={}, metrics={"roc_auc": 0.95})

    best = experiments.best_run(metric="roc_auc")
    assert best["run_name"] == "run_2"


def test_best_run_returns_none_when_no_history(tmp_path, monkeypatch):
    monkeypatch.setattr(experiments, "EXPERIMENTS_LOG_PATH", tmp_path / "experiments.jsonl")
    assert experiments.best_run() is None
