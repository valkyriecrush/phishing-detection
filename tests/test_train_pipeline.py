"""
Test d'intégration du pipeline d'entraînement sur un jeu de données
SYNTHÉTIQUE généré ici (le dossier data/ réel est volontairement exclu
du dépôt et du zip fourni par l'utilisateur — voir .gitignore). Ce test
valide que le code s'exécute sans erreur et que le contrat (pipeline
sklearn fitté, prédictions bornées entre 0 et 1) est respecté ; il ne
valide PAS la qualité du modèle sur les vraies données.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.evaluate import evasion_rate  # noqa: E402
from phishing.train import build_pipelines, cross_validate_models  # noqa: E402

LEGIT = [
    "Hi team, please find attached the Q3 report before our meeting tomorrow.",
    "Reminder: the office will be closed on Monday for the public holiday.",
    "Thanks for your help yesterday, the deployment went smoothly.",
    "Can we reschedule our call to 3pm? Let me know if that works.",
    "Here is the invoice for last month's consulting hours, as agreed.",
    "The quarterly numbers look good, revenue is up 8% year over year.",
    "Please review the attached contract draft and send comments by Friday.",
    "Happy birthday! Hope you have a great day with the team.",
    "The new onboarding guide is now available on the internal wiki.",
    "Lunch is on me today, let's celebrate closing the deal.",
] * 5

PHISHING = [
    "URGENT: Your account has been suspended! Click http://fake-bank.com to verify now.",
    "You WON a $1000 gift card!! Claim it immediately at http://scam.biz/claim",
    "Security alert: unusual login detected, confirm your password here http://phish.io",
    "Final notice: your payment failed, update your card details at http://evil-pay.com",
    "Dear user, verify your identity within 24h or your account will be deleted! http://x.io",
] * 10


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    texts = LEGIT + PHISHING
    labels = [0] * len(LEGIT) + [1] * len(PHISHING)
    return pd.DataFrame({"body": texts, "label": labels})


def test_build_pipelines_returns_expected_models():
    pipelines = build_pipelines()
    assert set(pipelines) == {"naive_bayes"}
    assert not any("logistic_regression" in name or name == "ensemble_nb_lr" for name in pipelines)


def test_pipeline_fits_and_predicts_within_bounds(synthetic_df):
    pipeline = build_pipelines()["naive_bayes"]
    pipeline.fit(synthetic_df["body"], synthetic_df["label"])
    proba = pipeline.predict_proba(["Click here now to verify your suspended account!!"])
    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0][1] <= 1.0


def test_cross_validate_models_runs_without_error(synthetic_df):
    results = cross_validate_models(synthetic_df, n_splits=3)
    assert "naive_bayes" in results
    for metrics in results.values():
        assert 0.0 <= metrics.accuracy <= 1.0
        assert 0.0 <= metrics.roc_auc <= 1.0


def test_evasion_rate_is_bounded(synthetic_df):
    pipeline = build_pipelines()["naive_bayes"]
    pipeline.fit(synthetic_df["body"], synthetic_df["label"])
    rate = evasion_rate(pipeline, PHISHING[:5])
    assert 0.0 <= rate <= 1.0
