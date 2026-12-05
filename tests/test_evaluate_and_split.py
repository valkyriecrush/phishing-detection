import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.data import (load_email_texts, rebalance,  # noqa: E402
                            train_test_split_by_source)
from phishing.evaluate import (bootstrap_confidence_interval,  # noqa: E402
                                compute_full_metrics,
                                find_cost_sensitive_threshold)
from sklearn.metrics import roc_auc_score  # noqa: E402


@pytest.fixture
def y_true_proba():
    rng = np.random.RandomState(0)
    y_true = np.array([0] * 50 + [1] * 50)
    # proba corrélée au vrai label mais bruitée, pour un cas réaliste
    y_proba = np.clip(y_true * 0.6 + rng.normal(0.2, 0.2, size=100), 0, 1)
    return y_true, y_proba


def test_compute_full_metrics_includes_pr_auc(y_true_proba):
    y_true, y_proba = y_true_proba
    metrics = compute_full_metrics(y_true, y_proba)
    assert "pr_auc" in metrics
    assert "roc_auc" in metrics
    assert 0.0 <= metrics["pr_auc"] <= 1.0


def test_find_cost_sensitive_threshold_penalizes_false_negatives_more(y_true_proba):
    y_true, y_proba = y_true_proba
    high_fn_cost = find_cost_sensitive_threshold(y_true, y_proba, cost_false_negative=20.0, cost_false_positive=1.0)
    high_fp_cost = find_cost_sensitive_threshold(y_true, y_proba, cost_false_negative=1.0, cost_false_positive=20.0)
    # pénaliser plus les FN doit pousser le seuil optimal plus bas (on détecte plus de phishing, quitte à avoir plus de FP)
    assert high_fn_cost["threshold"] <= high_fp_cost["threshold"]


def test_bootstrap_confidence_interval_contains_point_estimate(y_true_proba):
    y_true, y_proba = y_true_proba
    point_estimate = roc_auc_score(y_true, y_proba)
    ci = bootstrap_confidence_interval(roc_auc_score, y_true, y_proba, n_bootstrap=200)
    assert ci["ci_lower"] <= point_estimate <= ci["ci_upper"] or abs(ci["mean"] - point_estimate) < 0.1


def test_train_test_split_by_source_isolates_held_out_dataset():
    df = pd.DataFrame({
        "body": ["a1", "a2", "b1", "b2", "c1"],
        "label": [0, 1, 0, 1, 1],
        "source_file": ["Enron.csv", "Enron.csv", "CEAS_08.csv", "CEAS_08.csv", "Nigerian_Fraud.csv"],
    })
    x_train, x_test, y_train, y_test = train_test_split_by_source(df, held_out_sources=["Nigerian_Fraud.csv"])
    assert list(x_test) == ["c1"]
    assert len(x_train) == 4


def test_train_test_split_by_source_rejects_unknown_source():
    df = pd.DataFrame({"body": ["a"], "label": [0], "source_file": ["Enron.csv"]})
    with pytest.raises(ValueError):
        train_test_split_by_source(df, held_out_sources=["Unknown.csv"])


def test_rebalance_undersamples_majority_class():
    x = pd.Series([f"text{i}" for i in range(100)])
    y = pd.Series([0] * 80 + [1] * 20)
    x_bal, y_bal = rebalance(x, y, strategy="undersample")
    assert y_bal.value_counts().min() == y_bal.value_counts().max() == 20


def test_rebalance_skips_already_balanced_data():
    x = pd.Series([f"text{i}" for i in range(20)])
    y = pd.Series([0] * 10 + [1] * 10)
    x_bal, y_bal = rebalance(x, y)
    assert len(x_bal) == 20  # rien n'a changé


def test_load_email_texts_accepts_body_with_profile_metadata(tmp_path):
    path = tmp_path / "evasive.csv"
    pd.DataFrame({
        "age": [25],
        "workclass": ["Private"],
        "salary": [">50K"],
        "email": ["Urgent account notice. Please verify your account using the link below."],
    }).to_csv(path, index=False)

    assert load_email_texts(path) == [
        "Urgent account notice. Please verify your account using the link below."
    ]


def test_load_email_texts_accepts_email_or_body_column(tmp_path):
    path = tmp_path / "evasive.csv"
    pd.DataFrame({"email": ["  Phishing message  ", None]}).to_csv(path, index=False)
    assert load_email_texts(path) == ["Phishing message"]

    pd.DataFrame({"body": ["Another phishing message"]}).to_csv(path, index=False)
    assert load_email_texts(path) == ["Another phishing message"]

    pd.DataFrame({"phishing_email": ["Generated phishing message"]}).to_csv(path, index=False)
    assert load_email_texts(path) == ["Generated phishing message"]


def test_load_email_texts_rejects_address_only_column(tmp_path):
    path = tmp_path / "contacts.csv"
    pd.DataFrame({"email": ["person@example.com"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="adresses"):
        load_email_texts(path)


def test_rebalance_rejects_unimplemented_smote_strategy():
    x = pd.Series(["a", "b", "c"])
    y = pd.Series([0, 0, 1])
    with pytest.raises(ValueError, match="SMOTE"):
        rebalance(x, y, strategy="smote")
