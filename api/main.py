"""
API FastAPI pour exposer le modèle de détection de phishing.

Recommandation appliquée : "Exposer le modèle via une API (FastAPI) si
l'on veut l'intégrer ailleurs." Ça découple le modèle de Streamlit,
permet de l'appeler depuis un autre service, un script de monitoring,
ou l'app Streamlit elle-même (qui pourrait l'appeler en HTTP plutôt
que charger le pickle directement, utile si le modèle tourne ailleurs).

Lancer :
    uvicorn api.main:app --reload --port 8000

Tester :
    curl -X POST http://localhost:8000/predict \\
         -H "Content-Type: application/json" \\
         -d '{"text": "URGENT: verify your account now http://fake.com"}'
"""
from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from phishing import config  # noqa: E402
from phishing.preprocessing import legacy_preprocess  # noqa: E402

_state: dict = {"pipeline": None, "legacy_model": None, "legacy_vectorizer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_model()
    yield


app = FastAPI(
    title="Phishing Detection API",
    description="Détection d'e-mails de phishing — usage académique/recherche uniquement.",
    version="2.0.0",
    lifespan=lifespan,
)


class EmailRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Corps brut de l'e-mail à analyser")
    threshold: float = Field(0.5, ge=0.0, le=1.0, description="Seuil de décision phishing")


class PredictionResponse(BaseModel):
    label: str
    phishing_probability: float
    threshold_used: float
    model_source: str


def _load_model():
    """Charge le modèle une seule fois au démarrage (pas à chaque requête)."""
    if config.NB_MODEL_PATH.exists():
        _state["pipeline"] = joblib.load(config.NB_MODEL_PATH)
        _state["model_source"] = "naive_bayes.joblib"
        return
    legacy_vectorizer = config.MODELS_DIR / "vectorizer.pkl"
    legacy_model = config.MODELS_DIR / "multinomial_nb_model.pkl"
    if legacy_vectorizer.exists() and legacy_model.exists():
        import pickle

        _state["legacy_model"] = pickle.load(open(legacy_model, "rb"))
        _state["legacy_vectorizer"] = pickle.load(open(legacy_vectorizer, "rb"))
        _state["model_source"] = "legacy .pkl"
        return
    _state["model_source"] = None


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": _state.get("model_source") is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: EmailRequest) -> PredictionResponse:
    if _state.get("model_source") is None:
        raise HTTPException(
            status_code=503,
            detail=f"Aucun modèle trouvé dans {config.MODELS_DIR}. "
                   f"Lancer `python -m phishing.train` d'abord.",
        )

    if _state["pipeline"] is not None:
        proba = float(_state["pipeline"].predict_proba([request.text])[0][1])
    else:
        cleaned = legacy_preprocess(request.text)
        vec = _state["legacy_vectorizer"].transform([cleaned])
        proba = float(_state["legacy_model"].predict_proba(vec)[0][1])

    label = "phishing" if proba >= request.threshold else "legitimate"
    return PredictionResponse(
        label=label, phishing_probability=proba,
        threshold_used=request.threshold, model_source=_state["model_source"],
    )
