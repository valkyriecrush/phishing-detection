import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.features import META_FEATURE_NAMES, MetaFeaturesExtractor  # noqa: E402
from phishing.train import build_pipelines, hyperparameter_search  # noqa: E402

from .test_train_pipeline import LEGIT, PHISHING  # noqa: E402


@pytest.fixture
def synthetic_df() -> pd.DataFrame:
    texts = LEGIT + PHISHING
    labels = [0] * len(LEGIT) + [1] * len(PHISHING)
    return pd.DataFrame({"body": texts, "label": labels})


def test_meta_features_extractor_shape():
    extractor = MetaFeaturesExtractor()
    out = extractor.fit_transform(["URGENT click http://x.io !!", "hello team, see you tomorrow"])
    assert out.shape == (2, len(META_FEATURE_NAMES))
    assert out[0][META_FEATURE_NAMES.index("has_url")] == 1
    assert out[1][META_FEATURE_NAMES.index("has_url")] == 0


def test_heuristic_scores_strengthen_suspicious_email_features():
    extractor = MetaFeaturesExtractor()
    out = extractor.fit_transform([
        "URGENT: verify your password now! http://phish.xyz/account",
        "Hi team, the report is attached.",
    ])
    suspicious = out[0]
    legitimate = out[1]
    assert suspicious[META_FEATURE_NAMES.index("urgency_score")] > legitimate[META_FEATURE_NAMES.index("urgency_score")]
    assert suspicious[META_FEATURE_NAMES.index("credential_request_score")] > 0
    assert suspicious[META_FEATURE_NAMES.index("suspicious_url_score")] > 0


def test_french_and_spanish_terms_and_signal_combinations():
    extractor = MetaFeaturesExtractor()
    french, spanish = extractor.fit_transform([
        "Alerte de sécurité urgente : vérifiez votre compte sur http://exemple.xyz",
        "Aviso final urgente: actualiza tu tarjeta en http://ejemplo.xyz",
    ])

    assert french[META_FEATURE_NAMES.index("credential_request_score")] > 0
    assert french[META_FEATURE_NAMES.index("url_credential_combo")] == 1
    assert french[META_FEATURE_NAMES.index("urgency_url_combo")] == 1
    assert french[META_FEATURE_NAMES.index("threat_urgency_combo")] == 1
    assert spanish[META_FEATURE_NAMES.index("financial_lure_score")] > 0
    assert spanish[META_FEATURE_NAMES.index("financial_url_combo")] == 1
    assert spanish[META_FEATURE_NAMES.index("threat_urgency_combo")] == 1


def test_heuristic_terms_match_whole_words_only():
    extractor = MetaFeaturesExtractor()
    features = extractor.fit_transform(["This passwordless guide explains secure access."])[0]
    assert features[META_FEATURE_NAMES.index("credential_request_score")] == 0


def test_naive_bayes_pipeline_uses_text_and_heuristics(synthetic_df):
    pipeline = build_pipelines()["naive_bayes"]
    feature_union = pipeline.named_steps["features"]
    assert {name for name, _ in feature_union.transformer_list} == {
        "word_tfidf", "char_tfidf", "heuristics",
    }
    pipeline.fit(synthetic_df["body"], synthetic_df["label"])
    proba = pipeline.predict_proba(["Click now http://evil.io to verify!!"])
    assert 0.0 <= proba[0][1] <= 1.0


def test_only_naive_bayes_is_in_training_pipelines():
    assert set(build_pipelines()) == {"naive_bayes"}


def test_hyperparameter_search_returns_best_params(synthetic_df):
    result = hyperparameter_search(synthetic_df, "naive_bayes", n_splits=3)
    assert "clf__alpha" in result["best_params"]
    assert 0.0 <= result["best_score"] <= 1.0


def test_hyperparameter_search_rejects_unknown_model(synthetic_df):
    with pytest.raises(ValueError):
        hyperparameter_search(synthetic_df, "not_a_model")
