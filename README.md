# Phishing — Détection & évaluation de robustesse (v2, optimisé)

Pipeline de recherche en cybersécurité combinant NLP classique et outils
d'évaluation pour mesurer et renforcer un classifieur de phishing.
La génération locale Phi-2/GGUF est expérimentale et n'est pas configurée
de bout en bout dans cette version.

> Le projet original avait une commande cassée dans son README
> (`streamlit run apps/app.py`, alors que `app.py` est à la racine, et
> `apps/` ne contient que des prototypes). Corrigé ci-dessous.

## Structure

```
.
├── src/phishing/           # Package principal
│   ├── config.py           #   chemins + secrets via variables d'environnement
│   ├── preprocessing.py    #   nettoyage texte + features structurelles
│   ├── features.py         #   indicateurs structurels utilisés par Naive Bayes
│   ├── data.py              #   chargement, dédup, split (aléatoire / par source), rééquilibrage
│   ├── train.py             #   Naive Bayes avec TF-IDF mots/caractères + heuristiques
│   ├── evaluate.py          #   métriques (PR-AUC, seuil coût-sensible, bootstrap CI), taux d'évasion
│   ├── augmentation.py      #   synonymes WordNet + fautes de frappe simulées
│   ├── ai_detector.py       #   signal heuristique "texte généré par IA ?"
│   ├── experiments.py       #   journal d'expériences (alternative légère à MLflow)
│   └── generate.py          #   interface expérimentale d'inférence Phi-2/GGUF
├── app/streamlit_app.py     # Interface web (détection + onglet expérimental)
├── api/main.py              # API FastAPI (/predict, /health)
├── scripts/adversarial_retrain.py  # Boucle d'adversarial training en CLI
├── notebooks/phi2_finetune_qlora_corrige.ipynb  # Fine-tuning QLoRA de Phi-2 (à exécuter sur Kaggle, GPU requis)
├── tests/                   # 46 tests, exécutables sans data/ (données synthétiques)
├── data/                    # CSV sources (non versionnés, à fournir)
├── models/                  # Artefacts entraînés (non versionnés)
├── reports/                 # Métriques, journal d'expériences (générés)
├── requirements.txt
├── .env.example
└── README_OPTIMISATION.md   # Détail de chaque optimisation appliquée
```

## Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
python -m pip install -e .

cp .env.example .env            # Windows PowerShell : Copy-Item .env.example .env
```

## Préparer les données

Placer dans `data/` les fichiers suivants (voir `src/phishing/config.py`
pour la liste exacte) : `Enron.csv`, `CEAS_08.csv`, `Nigerian_Fraud.csv`,
`phishing_email.csv`. Chaque source doit exposer `label` et le texte du
message : généralement `body`, ou `text_combined` pour `phishing_email.csv`
(renommé automatiquement en `body`).

`adult_data.csv` n'est **pas** utilisé (dataset tabulaire de revenus,
sans rapport avec des e-mails — exclu volontairement, voir
`README_OPTIMISATION.md` §1).

Le ré-entraînement adversarial utilise par défaut
`models/filtered_phishing_emails.csv` pour les exemples à réinjecter.
Le CSV doit contenir les corps de messages dans `email`, `body` ou
`phishing_email`; des colonnes de métadonnées supplémentaires sont
permises. Le fichier transmis à `--holdout` suit le même format et doit
contenir des exemples distincts de ceux utilisés pour le ré-entraînement.

## Entraîner

```bash
# Pipeline complet : fusion + dédup + validation croisée 5-fold + entraînement final
python -m phishing.train

# Recherche d'hyperparamètres (grille) pour un modèle donné
python -c "
from phishing.data import build_merged_dataset
from phishing.train import hyperparameter_search
df = build_merged_dataset()
print(hyperparameter_search(df, 'naive_bayes'))
"
```

Résultats écrits dans `models/*.joblib` et `reports/metrics.json`.

## Lancer l'application web

```bash
streamlit run app/streamlit_app.py
```

La détection fonctionne dès qu'un modèle existe dans `models/` (y compris
les anciens `.pkl` fournis à l'origine, pris en charge pour compatibilité).

La génération locale n'est pas prête à l'emploi : le code attend un modèle
Phi-2 au format GGUF et `llama-cpp-python`, mais aucun fichier GGUF n'est
fourni et cette dépendance n'est pas déclarée dans `requirements.txt`.
Le chemin du modèle n'est pas encore centralisé dans `config.py`.
La détection, elle, ne dépend pas de Phi-2 ni d'un GPU.

## Lancer l'API

```bash
uvicorn api.main:app --reload --port 8000
# puis : curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
#        -d '{"text": "URGENT verify your account now http://fake.com"}'
```

## Fine-tuning Phi-2 (QLoRA, sur Kaggle)

Le fine-tuning GPU reste dans un notebook à exécuter sur Kaggle avec un
accélérateur compatible. Le notebook sauvegarde les artefacts Transformers/
PEFT; il ne produit pas de modèle GGUF.

L'interface d'inférence locale attend actuellement un modèle GGUF. La
conversion des artefacts du notebook vers ce format et la configuration de
l'environnement d'inférence ne sont pas fournies par le projet. Les CSV
d'exemples déjà disponibles peuvent néanmoins servir à mesurer la robustesse
du classifieur.

1. Uploader `notebooks/phi2_finetune_qlora_corrige.ipynb` sur Kaggle, attacher
   les datasets nécessaires (`generated_phishing_emails.csv`, `adult_data.csv`,
   `filtered_phishing_emails.csv`, le modèle NB) comme Kaggle Datasets/Models.
2. Exécuter (GPU activé). Télécharger `examples_phi2.csv`,
   `examples_base_phi2.csv` et `comparison_finetuned_vs_base.csv` depuis
   `/kaggle/working/`.
3. Ces CSV contiennent des exemples générés pour évaluer la robustesse du
   classifieur déjà entraîné. Le ré-entraînement adversarial du classifieur
   ne les utilise que si on les fournit explicitement avec `--evasive`.
   Pour comparer les sources :

```python
import joblib
import pandas as pd
from phishing import config
from phishing.evaluate import evasion_rate_by_source

finetuned = pd.read_csv("examples_phi2.csv")
base = pd.read_csv("examples_base_phi2.csv")
combined = pd.concat([finetuned, base], ignore_index=True)
pipeline = joblib.load(config.NB_MODEL_PATH)
result = evasion_rate_by_source(
    combined, pipeline, text_col="phishing_email", source_col="source",
)
```

Voir `README_OPTIMISATION.md` §"Round 3" pour le détail des bugs corrigés
dans ce notebook par rapport à l'original fourni.

## Mesurer la robustesse adversariale

```bash
python scripts/adversarial_retrain.py --holdout data/new_generated_emails.csv
```

Produit `reports/adversarial_retrain_metrics.json` avec le taux
d'évasion avant / après ré-entraînement — le tableau le plus utile
pour un rapport ou une soutenance.

## Tests

```bash
pytest -v
```

46 tests, tous exécutables sans `data/` (données synthétiques pour les
tests de pipeline/API). Voir `README_OPTIMISATION.md` pour le détail
de ce qui est couvert et de ce qui ne l'est pas.

## Disclaimer

Projet de recherche académique en cybersécurité défensive. Les e-mails
générés ne doivent jamais être utilisés à des fins malveillantes.
