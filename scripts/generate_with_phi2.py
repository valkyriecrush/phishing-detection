#!/usr/bin/env python3
"""
Génère un lot d'e-mails via le modèle Phi-2 fine-tuné au format GGUF,
et les sauvegarde en CSV, au même format que la sortie du notebook Kaggle 
(`phishing_email`, `theme`, `source`).

Usage à des fins de recherche en cybersécurité défensive uniquement :
mesurer/robustifier un classifieur de phishing. Ne pas utiliser pour cibler de
vrais destinataires.

Usage :
    python scripts/generate_with_phi2.py \
        --n-per-theme 10 \
        --out reports/examples_phi2_local.csv

Le CSV produit peut être évalué avec `evasion_rate_by_source()` ou servir
de `--holdout` à `scripts/adversarial_retrain.py`.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from phishing import config  # noqa: E402
from phishing.generate import EMAIL_THEMES, generate_with_finetuned_phi2  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_PROFILES = [
    "Employee in the finance department of a mid-size company",
    "University student checking their email during exam period",
    "Online shopper expecting a package delivery",
    "Remote worker using corporate VPN and cloud tools",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-per-theme", type=int, default=5,
                         help="Nombre d'e-mails générés par thème (profil choisi au hasard)")
    parser.add_argument("--language", default="English")
    
    # On récupère le dossier de rapports depuis config, ou un dossier par défaut
    default_out = getattr(config, "REPORTS_DIR", Path("reports")) / "examples_phi2_local.csv"
    parser.add_argument("--out", type=Path, default=default_out)
    args = parser.parse_args()

    # 1. Vérification du fichier GGUF
    model_path = getattr(config, "GGUF_MODEL_PATH", "./phi2-phishing-Q4.gguf")
    if not Path(model_path).exists():
        logger.error(
            "Modèle GGUF introuvable à l'emplacement : %s. "
            "Veuillez télécharger 'phi2-phishing-Q4.gguf' et le placer à cet endroit.",
            model_path,
        )
        sys.exit(1)

    rows = []
    logger.info("Début de la génération de %d emails par thème...", args.n_per_theme)
    
    for theme in EMAIL_THEMES:
        for i in range(args.n_per_theme):
            profile = DEFAULT_PROFILES[i % len(DEFAULT_PROFILES)]
            
            email = generate_with_finetuned_phi2(profile=profile, theme=theme, language=args.language)
            
            if email is None:
                logger.error("Échec de génération inattendu (modèle GGUF introuvable ou erreur d'inférence).")
                sys.exit(1)
                
            rows.append({"phishing_email": email, "theme": theme, "profile": profile})
            logger.info("Généré %d/%d pour le thème %r", i + 1, args.n_per_theme, theme)

    df = pd.DataFrame(rows)
    df["source"] = "phi2_local"
    
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    logger.info("Écrit %d e-mails dans %s", len(df), args.out)


if __name__ == "__main__":
    main()