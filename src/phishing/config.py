"""Configuration centralisée des chemins du projet."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()  # charge un éventuel fichier .env en local, silencieux si absent
except ImportError:
    pass

# --- Chemins -----------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("PHISHING_DATA_DIR", ROOT_DIR / "data"))
MODELS_DIR = Path(os.environ.get("PHISHING_MODELS_DIR", ROOT_DIR / "models"))
REPORTS_DIR = Path(os.environ.get("PHISHING_REPORTS_DIR", ROOT_DIR / "reports"))

for d in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

MERGED_DATA_PATH = DATA_DIR / "merged_data.csv"
VECTORIZER_PATH = MODELS_DIR / "vectorizer.joblib"
NB_MODEL_PATH = MODELS_DIR / "naive_bayes.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
FILTERED_EMAILS_PATH = MODELS_DIR / "filtered_phishing_emails.csv"

# ----------------------------------------------------------------------
# Modèle de génération Phi-2 (Format GGUF)
# ----------------------------------------------------------------------
# Modèle Phi-2 fine-tuné, fusionné et quantifié en 4-bit (optimisé pour CPU).
# >>> DÉPOSER ICI MANUELLEMENT : phi2-phishing-Q4.gguf <<<
# (Fichier généré sur Kaggle et téléchargé sur votre PC).
GGUF_MODEL_PATH = Path(os.environ.get("PHISHING_GGUF_PATH", MODELS_DIR / "phi2-phishing-Q4.gguf"))

# Datasets à fusionner. "adult_data.csv" est volontairement exclu :
# c'est un jeu de données tabulaire (revenus US) sans rapport avec
# des corps d'e-mails, il n'a pas sa place dans le corpus d'entraînement.
DATASET_FILES = [
    "Enron.csv",
    "CEAS_08.csv",
    "Nigerian_Fraud.csv",
    "phishing_email.csv",
]

RANDOM_STATE = 42