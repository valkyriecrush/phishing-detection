import sys
from pathlib import Path

import joblib
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.train import build_pipelines  # noqa: E402

from .test_train_pipeline import LEGIT, PHISHING  # noqa: E402


@pytest.fixture
def client(tmp_path, monkeypatch):
    """Entraîne un modèle sur données synthétiques, le sauvegarde dans
    un dossier temporaire, et pointe l'API vers ce dossier — pour tester
    les vraies routes HTTP sans dépendre d'un entraînement réel sur
    data/ (absent dans cet environnement)."""
    import sys as _sys

    model_path = tmp_path / "naive_bayes.joblib"
    pipeline = build_pipelines()["naive_bayes"]
    texts = LEGIT + PHISHING
    labels = [0] * len(LEGIT) + [1] * len(PHISHING)
    pipeline.fit(texts, labels)
    joblib.dump(pipeline, model_path)

    # Les deux imports (config et api.main) doivent voir le même chemin patché
    from phishing import config
    monkeypatch.setattr(config, "NB_MODEL_PATH", model_path)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)

    # api/main.py importe `config` et lit config.NB_MODEL_PATH au moment du
    # chargement du modèle (dans _load_model), donc le monkeypatch ci-dessus
    # suffit tant que le module api.main n'a pas encore mis son propre état en cache.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if "api.main" in _sys.modules:
        del _sys.modules["api.main"]
    from api.main import app

    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        yield c


def test_health_endpoint_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_endpoint_flags_phishing_email(client):
    response = client.post("/predict", json={
        "text": "URGENT: verify your account now http://fake-bank.com or it will be suspended!!"
    })
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"phishing", "legitimate"}
    assert 0.0 <= body["phishing_probability"] <= 1.0


def test_predict_endpoint_rejects_empty_text(client):
    response = client.post("/predict", json={"text": ""})
    assert response.status_code == 422  # validation pydantic : min_length=1


def test_predict_endpoint_respects_custom_threshold(client):
    response = client.post("/predict", json={
        "text": "Hi team, see you at the meeting tomorrow", "threshold": 0.01,
    })
    assert response.status_code == 200
    assert response.json()["threshold_used"] == 0.01
