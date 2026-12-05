import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.preprocessing import (  # noqa: E402
    clean_text,
    extract_meta_features,
    legacy_clean_text,
    legacy_preprocess,
)


def test_legacy_clean_text_strips_urls_and_digits():
    text = "URGENT!! Click http://evil.com NOW, ref: AB12CD"
    cleaned = legacy_clean_text(text)
    assert "http" not in cleaned
    assert "evil" not in cleaned  # supprimé car le mot contient un chiffre après nettoyage du domaine... 
    assert "ab12cd" not in cleaned


def test_legacy_preprocess_removes_stopwords():
    cleaned = legacy_preprocess("this is a test of the email system")
    # "this", "is", "a", "of", "the" sont des stopwords anglais
    assert "this" not in cleaned.split()
    assert "test" in cleaned or "email" in cleaned


def test_clean_text_preserves_url_marker():
    cleaned = clean_text("Click here: https://evil-bank.com/login now!")
    assert "urltoken" in cleaned
    assert "evil-bank" not in cleaned  # l'URL est remplacée, pas gardée telle quelle


def test_clean_text_is_idempotent_on_empty_string():
    assert clean_text("") == ""


def test_extract_meta_features_detects_links_and_urgency():
    text = "URGENT: verify your account now! http://phish.example $$$"
    features = extract_meta_features(text)
    assert features["n_links"] == 1
    assert features["n_exclamations"] == 1
    assert features["n_dollar"] == 3  # "$$$" = 3 occurrences du caractère
    assert features["urgency_word_count"] >= 2  # "urgent" + "verify"


def test_extract_meta_features_on_legit_looking_text():
    text = "Hi Marc, please find attached the report for Q3 as discussed yesterday."
    features = extract_meta_features(text)
    assert features["n_links"] == 0
    assert features["urgency_word_count"] == 0


def test_extract_meta_features_handles_non_string_input():
    # garde-fou : un NaN pandas (float) ne doit pas faire planter l'extraction
    features = extract_meta_features(float("nan"))
    assert isinstance(features["n_chars"], float)
