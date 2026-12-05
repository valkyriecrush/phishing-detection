"""Entraînement du classifieur Naive Bayes de détection.

Changements par rapport à apps/train_model.py :
- TF-IDF lexical + n-grammes de caractères + indicateurs structurels,
  combinés dans un seul pipeline Naive Bayes.
- Validation croisée stratifiée (5 folds) au lieu d'un split unique,
  pour une estimation plus fiable des performances.
- `random_state` fixé partout pour la reproductibilité.
- Les métriques (accuracy, precision, recall, f1, roc_auc) sont
  calculées et sérialisées dans reports/metrics.json au lieu d'être
  seulement imprimées dans un notebook.
- Sauvegarde via joblib (plus robuste que pickle brut pour les objets
  scikit-learn, notamment entre versions de Python/numpy).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from . import config
from .data import build_merged_dataset, train_test_split_safe
from .features import MetaFeaturesExtractor
from .preprocessing import clean_text

logger = logging.getLogger(__name__)


@dataclass
class ModelMetrics:
    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float


def _make_word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )


def _make_features() -> FeatureUnion:
    """Combine lexical, character-level and heuristic evidence.

    Les indicateurs heuristiques sont fittés par Naive Bayes au même titre
    que les caractéristiques TF-IDF : ils renforcent les analogies du modèle
    sans remplacer sa règle de décision ni former un second classificateur.
    """
    return FeatureUnion([
        ("word_tfidf", _make_word_vectorizer()),
        ("char_tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=100_000,
            sublinear_tf=True,
        )),
        ("heuristics", MetaFeaturesExtractor()),
    ])


def build_pipelines() -> Dict[str, Pipeline]:
    """Un Pipeline par modèle : le vectorizer est fitté UNIQUEMENT sur
    train à l'intérieur de chaque fold de validation croisée, ce qui
    élimine toute fuite de données train/test."""
    return {
        "naive_bayes": Pipeline([
            ("features", _make_features()),
            ("clf", MultinomialNB()),
        ]),
    }


# Grilles d'hyperparamètres restreintes, pensées pour un petit corpus et
# un temps de recherche raisonnable — pas une recherche exhaustive.
# Pour une recherche plus large, remplacer GridSearchCV par Optuna, qui
# échantillonne intelligemment au lieu d'une grille complète.
_PARAM_GRIDS = {
    "naive_bayes": {"clf__alpha": [0.1, 0.5, 1.0, 2.0]},
}


def hyperparameter_search(df: pd.DataFrame, model_name: str, n_splits: int = 5) -> dict:
    """Recherche d'hyperparamètres par grille, avec validation croisée
    stratifiée. Retourne les meilleurs paramètres et le score associé,
    sans modifier `build_pipelines()` (le pipeline par défaut reste
    raisonnable même sans recherche, pour ne pas bloquer un premier run)."""
    if model_name not in _PARAM_GRIDS:
        raise ValueError(f"Pas de grille définie pour {model_name!r}. "
                          f"Disponibles : {list(_PARAM_GRIDS)}")

    pipeline = build_pipelines()[model_name]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    search = GridSearchCV(pipeline, _PARAM_GRIDS[model_name], scoring="roc_auc", cv=skf, n_jobs=1)
    search.fit(df["body"], df["label"])
    logger.info("Meilleurs paramètres pour %s : %s (roc_auc=%.3f)",
                model_name, search.best_params_, search.best_score_)
    return {"model_name": model_name, "best_params": search.best_params_,
            "best_score": float(search.best_score_)}


def _compute_metrics(name: str, y_true, y_pred, y_proba) -> ModelMetrics:
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                  recall_score, roc_auc_score)

    return ModelMetrics(
        model_name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_proba)),
    )


def cross_validate_models(df: pd.DataFrame, n_splits: int = 5) -> Dict[str, ModelMetrics]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    results: Dict[str, ModelMetrics] = {}

    for name, pipeline in build_pipelines().items():
        y_proba = cross_val_predict(
            pipeline, df["body"], df["label"], cv=skf, method="predict_proba",
        )[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)
        metrics = _compute_metrics(name, df["label"], y_pred, y_proba)
        results[name] = metrics
        logger.info("%s — CV 5-fold: acc=%.3f f1=%.3f auc=%.3f",
                     name, metrics.accuracy, metrics.f1, metrics.roc_auc)
    return results


def train_final_models(df: pd.DataFrame) -> Dict[str, Pipeline]:
    """Entraîne les modèles finaux sur un split train/test unique
    (après la validation croisée ci-dessus, qui sert à choisir
    l'approche), puis sauvegarde modèles + vectorizers + métriques."""
    x_train, x_test, y_train, y_test = train_test_split_safe(df)

    fitted: Dict[str, Pipeline] = {}
    test_metrics: Dict[str, dict] = {}

    for name, pipeline in build_pipelines().items():
        pipeline.fit(x_train, y_train)
        y_proba = pipeline.predict_proba(x_test)[:, 1]
        y_pred = pipeline.predict(x_test)
        metrics = _compute_metrics(name, y_test, y_pred, y_proba)
        test_metrics[name] = asdict(metrics)
        fitted[name] = pipeline
        logger.info("%s — test holdout: acc=%.3f f1=%.3f auc=%.3f",
                     name, metrics.accuracy, metrics.f1, metrics.roc_auc)

    joblib.dump(fitted["naive_bayes"], config.NB_MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False))
    logger.info("Modèles sauvegardés dans %s, métriques dans %s",
                config.MODELS_DIR, config.METRICS_PATH)
    return fitted


def run_full_pipeline() -> Dict[str, dict]:
    """Point d'entrée unique : charge/fusionne les données, valide par
    cross-validation, entraîne les modèles finaux, retourne les métriques."""
    df = build_merged_dataset()
    cv_results = cross_validate_models(df)
    train_final_models(df)
    return {name: asdict(m) for name, m in cv_results.items()}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    summary = run_full_pipeline()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
