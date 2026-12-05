import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.evaluate import evasion_rate_by_source  # noqa: E402
from phishing import generate  # noqa: E402
from phishing.train import build_pipelines  # noqa: E402

from .test_train_pipeline import LEGIT, PHISHING  # noqa: E402


def test_generated_phi2_examples_can_be_evaluated_by_source():
    """Les exemples Phi-2 évaluent le classifieur, sans entraîner Phi-2."""
    examples = pd.DataFrame({
        "phishing_email": [
            "URGENT verify your account now http://fake-bank.com!!",
            "Your payment failed, click http://scam.biz to update your card",
            "hello there is a problem please click link",
        ],
        "source": ["phi2_finetuned", "phi2_finetuned", "phi2_base"],
    })

    pipeline = build_pipelines()["naive_bayes"]
    texts = LEGIT + PHISHING
    labels = [0] * len(LEGIT) + [1] * len(PHISHING)
    pipeline.fit(texts, labels)

    result = evasion_rate_by_source(
        examples, pipeline, text_col="phishing_email", source_col="source",
    )
    assert set(result["source"]) == {"phi2_finetuned", "phi2_base"}
    assert result["evasion_rate"].between(0.0, 1.0).all()


def test_finetuned_phi2_generation_does_not_read_classifier_csv(monkeypatch):
    """Vérifie que la génération GGUF n'essaie pas de charger de CSV et utilise le bon format."""
    
    # On crée un faux modèle qui imite l'API de llama-cpp-python
    class FakeLlama:
        def __call__(self, prompt, **kwargs):
            # On vérifie que le prompt contient bien nos variables
            assert "finance employee" in prompt
            assert "security alert" in prompt
            # llama-cpp-python renvoie un dictionnaire avec cette structure exacte
            return {"choices": [{"text": "Generated robustness example"}]}

    # On remplace le chargeur de modèle par notre faux modèle
    monkeypatch.setattr(generate, "_load_finetuned_generator", lambda: FakeLlama())

    def fail_if_csv_is_loaded():
        raise AssertionError("Phi-2 inference must not load classifier CSV examples")

    monkeypatch.setattr(
        generate, "load_evasive_examples", fail_if_csv_is_loaded, raising=False,
    )

    result = generate.generate_with_finetuned_phi2("finance employee", "security alert")

    assert result == "Generated robustness example"


def test_finetuned_phi2_generation_returns_none_if_model_missing(monkeypatch):
    """Vérifie que la fonction renvoie None si le fichier GGUF est introuvable."""
    
    # On simule un échec de chargement (fichier absent) en retournant None
    monkeypatch.setattr(generate, "_load_finetuned_generator", lambda: None)

    result = generate.generate_with_finetuned_phi2("finance employee", "security alert")
    
    assert result is None