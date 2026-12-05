"""
Évaluation de la robustesse adversariale — le cœur scientifique du projet.

Avant : les e-mails générés qui passaient le filtre étaient juste
collectés dans filtered_phishing_emails.csv, sans mesure chiffrée ni
boucle de ré-entraînement formalisée.

Après : on formalise deux choses qui manquaient pour transformer
l'observation ("le LLM arrive à tromper le modèle") en résultat
mesurable et reproductible pour un rapport :

1. `evasion_rate` : % d'e-mails de phishing générés par LLM qui sont
   classés "légitime" par un modèle donné.
2. `adversarial_retrain_cycle` : ré-entraîne le modèle en intégrant les
   exemples d'évasion au jeu d'entraînement, puis réévalue le taux
   d'évasion sur un jeu d'e-mails GÉNÉRÉS SÉPARÉMENT (jamais vus à
   l'entraînement), pour mesurer honnêtement le gain de robustesse.
"""
from __future__ import annotations

import logging
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Évaluation au-delà de l'accuracy : PR-AUC, seuil coût-sensible, bootstrap
# ----------------------------------------------------------------------

def compute_full_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """Accuracy/precision/recall/F1/ROC-AUC + PR-AUC (average precision).

    La PR-AUC est plus informative que la ROC-AUC sur un jeu déséquilibré
    (ce qui est le cas ici : moins d'e-mails légitimes que de phishing
    selon les sources), car elle ne se laisse pas gonfler par les vrais
    négatifs, très nombreux.
    """
    from sklearn.metrics import (accuracy_score, average_precision_score,
                                  f1_score, precision_score, recall_score,
                                  roc_auc_score)

    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
    }


def find_cost_sensitive_threshold(
    y_true, y_proba, cost_false_negative: float = 5.0, cost_false_positive: float = 1.0,
) -> dict:
    """Cherche le seuil de décision qui minimise le coût attendu, plutôt
    que d'utiliser 0.5 par défaut.

    Un phishing raté (faux négatif) est en général bien plus coûteux
    qu'un e-mail légitime classé à tort comme phishing (faux positif) —
    d'où un coût par défaut 5x plus élevé pour les FN, ajustable selon
    le contexte métier.
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    thresholds = np.linspace(0.01, 0.99, 99)
    best = {"threshold": 0.5, "expected_cost": float("inf")}

    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        cost = fn * cost_false_negative + fp * cost_false_positive
        if cost < best["expected_cost"]:
            best = {"threshold": float(t), "expected_cost": float(cost), "n_fn": fn, "n_fp": fp}

    logger.info("Seuil optimal (coût FN=%.1f, FP=%.1f) : %.2f (coût=%.1f, FN=%d, FP=%d)",
                cost_false_negative, cost_false_positive,
                best["threshold"], best["expected_cost"], best.get("n_fn", 0), best.get("n_fp", 0))
    return best


def bootstrap_confidence_interval(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true, y_proba, n_bootstrap: int = 1000, ci: float = 0.95, random_state: int = 42,
) -> dict:
    """Intervalle de confiance par bootstrap pour une métrique donnée
    (ex: roc_auc_score). Permet de dire "0.94 [0.91, 0.96]" dans un
    rapport plutôt qu'un chiffre nu qui masque la variance de l'échantillon
    de test, surtout si celui-ci est petit.
    """
    rng = np.random.RandomState(random_state)
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    n = len(y_true)
    scores = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        y_t, y_p = y_true[idx], y_proba[idx]
        if len(np.unique(y_t)) < 2:
            continue  # métrique non définie si un seul label dans l'échantillon
        scores.append(metric_fn(y_t, y_p))

    alpha = (1 - ci) / 2
    lower, upper = np.percentile(scores, [alpha * 100, (1 - alpha) * 100])
    return {
        "mean": float(np.mean(scores)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "ci_level": ci,
        "n_bootstrap_valid": len(scores),
    }


def compare_models_against_attacks(
    pipelines: dict[str, Pipeline], attack_texts: Sequence[str],
) -> pd.DataFrame:
    """Compare plusieurs modèles de défense (NB, LR, ensemble...) face
    aux mêmes e-mails adversariaux, pour justifier le choix du modèle
    final dans un rapport plutôt que de se fier à un seul chiffre."""
    rows = []
    for name, pipeline in pipelines.items():
        rows.append({"model": name, "evasion_rate": evasion_rate(pipeline, attack_texts)})
    return pd.DataFrame(rows).sort_values("evasion_rate")


def evasion_rate(pipeline: Pipeline, phishing_texts: Sequence[str]) -> float:
    """Fraction d'e-mails de phishing (label réel = 1) classés à tort
    comme légitimes (label prédit = 0) par le pipeline donné."""
    if not phishing_texts:
        return 0.0
    preds = pipeline.predict(list(phishing_texts))
    evaded = sum(1 for p in preds if p == 0)
    rate = evaded / len(phishing_texts)
    logger.info("Taux d'évasion : %d/%d (%.1f%%)", evaded, len(phishing_texts), rate * 100)
    return rate


def evasion_rate_by_source(df: pd.DataFrame, pipeline: Pipeline,
                            text_col: str = "email", source_col: str = "source") -> pd.DataFrame:
    """Taux d'évasion détaillé par source de génération, pour comparer
    les sorties Phi-2 et d'autres jeux d'évaluation."""
    rows = []
    for source, group in df.groupby(source_col):
        rows.append({
            "source": source,
            "n_examples": len(group),
            "evasion_rate": evasion_rate(pipeline, group[text_col].tolist()),
        })
    return pd.DataFrame(rows).sort_values("evasion_rate", ascending=False)


def adversarial_retrain_cycle(
    base_train_texts: Iterable[str],
    base_train_labels: Iterable[int],
    evasive_examples: Sequence[str],
    build_pipeline_fn,
    holdout_evasive_examples: Sequence[str],
) -> dict:
    """Un cycle d'adversarial training.

    Paramètres
    ----------
    base_train_texts / base_train_labels : corpus d'entraînement original.
    evasive_examples : e-mails de phishing générés qui ont trompé le
        modèle précédent (label 1, à réinjecter dans l'entraînement).
    build_pipeline_fn : callable sans argument retournant un nouveau
        Pipeline non entraîné (ex: `train.build_pipelines()["naive_bayes"]`).
    holdout_evasive_examples : NOUVEAUX exemples générés, jamais vus,
        utilisés uniquement pour mesurer le taux d'évasion après
        ré-entraînement. Réutiliser `evasive_examples` ici donnerait un
        résultat artificiellement optimiste.

    Retourne un dict avec le taux d'évasion avant/après et le delta.
    """
    texts = list(base_train_texts) + list(evasive_examples)
    labels = list(base_train_labels) + [1] * len(evasive_examples)

    pipeline = build_pipeline_fn()
    pipeline.fit(texts, labels)

    rate_after = evasion_rate(pipeline, holdout_evasive_examples)
    return {
        "n_evasive_added": len(evasive_examples),
        "n_holdout": len(holdout_evasive_examples),
        "evasion_rate_after_retrain": rate_after,
        "retrained_pipeline": pipeline,
    }
