"""
Suivi des expériences.

Recommandation appliquée : "Versionner les modèles et les expériences
avec MLflow ou DVC, car des .pkl dans le dépôt ne suffisent pas."

Choix assumé : plutôt que d'ajouter une dépendance lourde (serveur
MLflow, DVC + un remote de stockage) pour un projet de cette taille,
ce module journalise chaque run d'entraînement (params, métriques,
horodatage, hash du modèle) dans un fichier JSONL append-only. C'est
largement suffisant pour tracer "quel run a produit quel .joblib" dans
un projet solo/académique. Si le projet grandit (plusieurs
contributeurs, besoin de comparer des dizaines de runs visuellement),
migrer vers MLflow est la suite logique — l'interface `log_run()`
ci-dessous est volontairement proche de `mlflow.log_metrics()` pour
rendre cette migration triviale.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)

EXPERIMENTS_LOG_PATH = config.REPORTS_DIR / "experiments.jsonl"


def _file_hash(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def log_run(run_name: str, params: dict[str, Any], metrics: dict[str, Any],
            artifact_paths: list[Path] | None = None) -> dict:
    """Ajoute une ligne au journal d'expériences. Ne touche jamais aux
    lignes précédentes (append-only), ce qui permet de reconstituer
    l'historique complet des tentatives, y compris les ratées."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "params": params,
        "metrics": metrics,
        "artifacts": {p.name: _file_hash(p) for p in (artifact_paths or [])},
    }
    EXPERIMENTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with EXPERIMENTS_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    logger.info("Run '%s' journalisé dans %s", run_name, EXPERIMENTS_LOG_PATH)
    return entry


def load_history() -> list[dict]:
    if not EXPERIMENTS_LOG_PATH.exists():
        return []
    with EXPERIMENTS_LOG_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def best_run(metric: str = "roc_auc", model_key: str | None = None) -> dict | None:
    """Retrouve le run avec la meilleure valeur d'une métrique donnée,
    pour répondre vite à "quel est mon meilleur modèle jusqu'ici ?"."""
    history = load_history()
    scored = []
    for entry in history:
        value = entry["metrics"].get(model_key, {}).get(metric) if model_key else entry["metrics"].get(metric)
        if value is not None:
            scored.append((value, entry))
    if not scored:
        return None
    return max(scored, key=lambda t: t[0])[1]
