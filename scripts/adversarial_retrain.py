#!/usr/bin/env python3
"""
Boucle d'adversarial training : mesure l'amélioration de robustesse
apportée par le ré-entraînement sur des exemples d'évasion.

Usage :
    python scripts/adversarial_retrain.py \\
        --evasive models/filtered_phishing_emails.csv \\
        --holdout data/new_generated_emails.csv

Le CSV "evasive" doit contenir une colonne `email` (exemples déjà
collectés et utilisés pour le ré-entraînement). Le CSV "holdout" doit
contenir des exemples GÉNÉRÉS SÉPARÉMENT (nouveau run de LLM), pour
mesurer le taux d'évasion après coup sans biais d'optimisme.

Résultat : reports/adversarial_retrain_metrics.json avec le taux
d'évasion avant / après, à utiliser tel quel dans un rapport.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing import config  # noqa: E402
from phishing.data import build_merged_dataset, load_email_texts, train_test_split_safe  # noqa: E402
from phishing.evaluate import adversarial_retrain_cycle, evasion_rate  # noqa: E402
from phishing.train import build_pipelines  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_email_column(path: Path) -> list[str]:
    return load_email_texts(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evasive", type=Path, default=config.FILTERED_EMAILS_PATH,
                         help="CSV des exemples d'évasion à réinjecter dans l'entraînement")
    parser.add_argument("--holdout", type=Path, required=True,
                         help="CSV de NOUVEAUX exemples générés, pour l'évaluation post-retrain")
    parser.add_argument("--model", choices=["naive_bayes"], default="naive_bayes")
    args = parser.parse_args()

    if not args.evasive.exists():
        raise FileNotFoundError(f"Fichier d'exemples d'évasion introuvable : {args.evasive}")
    if not args.holdout.exists():
        raise FileNotFoundError(f"Fichier holdout introuvable : {args.holdout}")

    evasive_examples = _load_email_column(args.evasive)
    holdout_examples = _load_email_column(args.holdout)
    logger.info("Exemples d'évasion (train) : %d — holdout (éval) : %d",
                len(evasive_examples), len(holdout_examples))

    df = build_merged_dataset(save=False)
    x_train, _, y_train, _ = train_test_split_safe(df)

    baseline_pipeline = build_pipelines()[args.model]
    baseline_pipeline.fit(x_train, y_train)
    rate_before = evasion_rate(baseline_pipeline, holdout_examples)

    result = adversarial_retrain_cycle(
        base_train_texts=x_train,
        base_train_labels=y_train,
        evasive_examples=evasive_examples,
        build_pipeline_fn=lambda: build_pipelines()[args.model],
        holdout_evasive_examples=holdout_examples,
    )

    summary = {
        "model": args.model,
        "evasion_rate_before": rate_before,
        "evasion_rate_after_retrain": result["evasion_rate_after_retrain"],
        "delta": rate_before - result["evasion_rate_after_retrain"],
        "n_evasive_added": result["n_evasive_added"],
        "n_holdout": result["n_holdout"],
    }
    out_path = config.REPORTS_DIR / "adversarial_retrain_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("Résumé sauvegardé : %s", out_path)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
