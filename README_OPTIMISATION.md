# Optimisations appliquées au projet Phishing

Ce document fait le lien entre chaque recommandation discutée et le code
réellement modifié dans ce dépôt. Tout ce qui est décrit ici a été
**écrit et testé** (11 tests unitaires/intégration passent, voir `tests/`),
à l'exception des parties qui nécessitent les vrais CSV de `data/`
(absents du zip fourni, exclus par `.gitignore` dans le projet d'origine).

## 1. Données

| Problème original | Correction |
|---|---|
| `adult_data.csv` (dataset tabulaire de revenus) fusionné avec les e-mails | Retiré de `config.DATASET_FILES` (`src/phishing/data.py`) |
| Pas de déduplication | `clean_and_dedupe()` supprime doublons et lignes vides, logge le volume retiré |
| Pas de vérification du déséquilibre de classes | `clean_and_dedupe()` avertit si une classe < 30% |
| Risque de fuite train/test | `train_test_split_safe()` isole explicitement le split, appelé **avant** tout `fit` de vectorizer |

**Fichier** : `src/phishing/data.py`

## 2. Prétraitement

| Problème original | Correction |
|---|---|
| Suppression destructive des URLs, chiffres, ponctuation (perd des signaux discriminants) | Nouvelle fonction `clean_text()` qui remplace les URLs par un marqueur (`urltoken`) au lieu de les supprimer |
| Aucune feature structurelle (liens, urgence, majuscules) | `extract_meta_features()` : nombre de liens, ratio de majuscules, mots d'urgence, `$`, `!`, présence de HTML |
| Rechargement de NLTK à chaque appel | `@lru_cache` sur `_get_stopwords()` / `_get_lemmatizer()` |
| Compatibilité avec les `.pkl` fournis | `legacy_clean_text()` / `legacy_preprocess()` reproduisent EXACTEMENT l'ancien pipeline, pour que `vectorizer.pkl` et `multinomial_nb_model.pkl` restent utilisables sans ré-entraînement |

**Fichier** : `src/phishing/preprocessing.py` — testé dans `tests/test_preprocessing.py`
(2 bugs réels trouvés et corrigés pendant l'écriture des tests : le marqueur d'URL
perdait sa ponctuation lors du strip des tokens, et un test de comptage de `$`
était lui-même faux — corrigés tous les deux).

## 3. Modèle

| Problème original | Correction |
|---|---|
| `CountVectorizer` seul | `TfidfVectorizer(ngram_range=(1,2), min_df=2, max_df=0.9, sublinear_tf=True)` |
| Plusieurs modèles à maintenir | Le pipeline est recentré sur un seul Naive Bayes |
| Les variations d'orthographe échappent au TF-IDF par mots | N-grammes de caractères ajoutés au TF-IDF lexical |
| Les indices structurels ne sont pas exploités par Naive Bayes | Indicateurs binaires (liens, HTML, urgence, majuscules, etc.) ajoutés comme caractéristiques apprises |
| Split unique, pas de validation croisée | `cross_validate_models()` : `StratifiedKFold(n_splits=5)` + `cross_val_predict` |
| `pickle` brut | `joblib.dump/load`, plus robuste entre versions scikit-learn |
| Pas de `random_state` partout | Fixé dans `config.RANDOM_STATE = 42`, propagé partout |

**Fichier** : `src/phishing/train.py` — testé dans `tests/test_train_pipeline.py`
sur un jeu de données synthétique (puisque les vrais CSV sont absents du zip),
ce qui valide que le pipeline s'exécute et respecte ses contraintes (probabilités
bornées [0,1]), sans se prononcer sur la qualité réelle du modèle.

## 4. Robustesse adversariale (le cœur scientifique du projet)

C'est le point qui manquait le plus dans l'original : des e-mails qui
contournaient le filtre étaient collectés, mais rien ne mesurait
**combien** ni ne formalisait une boucle de défense.

| Ajout | Détail |
|---|---|
| `evasion_rate()` | % d'e-mails de phishing générés classés "légitime" |
| `evasion_rate_by_source()` | Même mesure, ventilée par source de génération (notamment Phi-2) |
| `adversarial_retrain_cycle()` | Ré-entraîne avec les exemples d'évasion injectés, puis réévalue sur un **jeu holdout séparé** (jamais vu) pour un résultat honnête |
| `scripts/adversarial_retrain.py` | CLI prête à l'emploi : `python scripts/adversarial_retrain.py --holdout data/new_emails.csv` → produit `reports/adversarial_retrain_metrics.json` avec le delta avant/après |

**Fichiers** : `src/phishing/evaluate.py`, `scripts/adversarial_retrain.py`

C'est ce script qui permet de produire le tableau "avant / après adversarial
training" recommandé pour une soutenance.

## 5. Sécurité et secrets

| Problème original | Correction |
|---|---|
| Secrets Azure/Mistral chargés en dur dans l'application d'origine | Les fournisseurs Azure/Mistral ont été retirés. L'inférence locale Phi-2/GGUF reste expérimentale et n'est pas configurée de bout en bout. |

**Fichiers** : `src/phishing/config.py`, `.env.example`, `.gitignore` mis à jour

## 6. Ingénierie logicielle

| Problème original | Correction |
|---|---|
| `app.py`, `app_no_mistral.py`, `apps/nv.py`, `apps/app_personalisé.py` : 4 fichiers quasi identiques (même logique de nettoyage/prédiction copiée-collée) | Fusionnés en **un seul** `app/streamlit_app.py`, avec `@st.cache_resource` pour ne charger le modèle qu'une fois |
| `main.py` = conversion brute du notebook | Logique réutilisable extraite dans `src/phishing/*.py`, testable indépendamment de Streamlit/Jupyter |
| Aucun test | 11 tests (`tests/`), exécutés et passés dans cet environnement |
| `requirements.txt` = `pip freeze` brut (~300 paquets) | `requirements.txt` curaté, uniquement les paquets réellement importés, groupés par usage |
| Pas de `pyproject.toml` | Ajouté, configure `pytest` (`pythonpath = ["src"]`) |

## 7. Ce qui n'a volontairement pas été refait

- **Le ré-entraînement réel sur les vraies données** : `data/*.csv` est absent
  du zip fourni (exclu par le `.gitignore` original). Le pipeline est prêt
  (`python -m phishing.train` une fois les CSV en place) mais je ne peux
  pas produire de vrais chiffres de performance sans ces fichiers.
- **Les appels Azure OpenAI / Mistral** : retirés du projet; la génération
  conservée utilise l'adaptateur Phi-2 local.
- **Fine-tuning d'un transformer** (DistilBERT/RoBERTa), évoqué comme piste
  "ambitieuse" — hors scope d'une passe d'optimisation, mais l'architecture
  en pipelines scikit-learn rend l'ajout d'un futur `TransformerClassifier`
  direct : il suffirait d'ajouter une entrée dans `build_pipelines()`.

## Round 2 — points restants appliqués

La première passe couvrait les optimisations "rapides". Voici les points
"moyens" et "ambitieux" de la liste initiale, désormais aussi appliqués
et testés (26 tests supplémentaires, 37 au total à cette étape; 46 tests
dans la suite actuelle).

| Recommandation | Statut | Fichier |
|---|---|---|
| Split par source/période pour généraliser | ⚠️ `train_test_split_by_source()` est disponible, mais le pipeline standard utilise encore un split aléatoire stratifié | `src/phishing/data.py`, `src/phishing/train.py` |
| Sous-échantillonnage | ✅ `rebalance(strategy="undersample")` est disponible; SMOTE n'est pas pris en charge sur du texte brut | `src/phishing/data.py` |
| GridSearchCV / recherche d'hyperparamètres | ✅ `hyperparameter_search()` avec une grille Naive Bayes (`alpha`) | `src/phishing/train.py` |
| Naive Bayes sur texte et indices structurels | ✅ TF-IDF lexical + n-grammes de caractères + indicateurs binaires dans le même pipeline | `src/phishing/features.py`, `train.py` |
| Plusieurs modèles / ensemble | Retirés; le pipeline n'entraîne et ne sauvegarde que Naive Bayes | `src/phishing/train.py` |
| PR-AUC | ✅ `compute_full_metrics()` | `src/phishing/evaluate.py` |
| Seuil coût-sensible (FN plus coûteux que FP) | ✅ `find_cost_sensitive_threshold()` | `src/phishing/evaluate.py` |
| Intervalles de confiance bootstrap | ✅ `bootstrap_confidence_interval()` | `src/phishing/evaluate.py` |
| Comparer plusieurs défenses face aux mêmes attaques | ✅ `compare_models_against_attacks()` | `src/phishing/evaluate.py` |
| Augmentation (synonymes, fautes de frappe) | ✅ `synonym_substitution()`, `inject_typos()`, `augment_corpus()` | `src/phishing/augmentation.py` |
| Détection de texte IA comme signal complémentaire | ✅ heuristique stylométrique `ai_generated_likelihood()` — **limite assumée** : ce n'est pas une vraie perplexité GPT-2, voir docstring | `src/phishing/ai_detector.py` |
| Versionner expériences (MLflow/DVC) | ✅ alternative légère `log_run()`/`best_run()` en JSONL append-only — **choix assumé** : pas de MLflow pour rester sans dépendance serveur, voir docstring | `src/phishing/experiments.py` |
| Pinner les versions dans requirements.txt | ✅ versions en `==`, avec distinction explicite entre versions vérifiées par installation réelle et versions non vérifiées (LLM/viz) | `requirements.txt` |
| Corriger le README (commande streamlit cassée) | ✅ `README.md` racine réécrit avec les vraies commandes (`streamlit run app/streamlit_app.py`) | `README.md` |
| Exposer le modèle via une API (FastAPI) | ✅ `/predict`, `/health`, testé avec `TestClient` | `api/main.py` |

### Ce qui reste explicitement hors scope (et pourquoi)

- **Analyse des en-têtes SPF/DKIM** : les datasets fournis (Enron, CEAS,
  Nigerian Fraud) exposent un corps de texte, pas les en-têtes SMTP
  bruts. Sans cette donnée source, rien à analyser — ce n'est pas un
  choix d'optimisation mais une limite des données disponibles.
- **Fine-tuning DistilBERT/RoBERTa** : demande un budget de calcul
  (GPU) et un temps d'entraînement hors du cadre d'une passe
  d'optimisation de code. L'architecture en `Pipeline` scikit-learn
  rend l'ajout futur direct : il suffirait d'écrire un wrapper
  `TransformerClassifier` compatible `fit`/`predict_proba` et de
  l'ajouter à `build_pipelines()`.
- **Détection par perplexité réelle (GPT-2)** : remplacée par une
  heuristique stylométrique rapide, documentée comme signal faible.
  Une vraie implémentation chargerait un modèle de langage et calculerait
  la perplexité moyenne par token — coûteux en temps de calcul pour un
  gain marginal à ce stade du projet.
- **MLflow serveur / DVC + remote** : remplacés par un journal JSONL
  local. Pertinent de migrer vers MLflow si le projet passe à plusieurs
  contributeurs ou dizaines de runs à comparer visuellement.
- **Optuna** à la place de GridSearchCV : GridSearchCV suffit pour 2-4
  hyperparamètres sur une grille restreinte ; Optuna apporte un vrai
  gain seulement à partir d'un espace de recherche plus large
  (plusieurs modèles, 5+ hyperparamètres continus).

## Round 3 — fine-tuning Phi-2/QLoRA (`Kaggle_code.ipynb`)

Ce notebook (fourni séparément) fine-tune Phi-2 via QLoRA pour générer des
e-mails de phishing personnalisés, puis compare le modèle fine-tuné à Phi-2
de base face au détecteur Naive Bayes.

**Décision d'intégration** : Le fine-tuning GPU reste un `.ipynb` exécuté sur
Kaggle (aucun GPU disponible dans ce package local). Le classifieur est
entraîné sur ses CSV de données; les sorties Phi-2 (CSV d'e-mails générés)
servent à évaluer sa robustesse. Elles ne sont ajoutées à son entraînement
que si elles sont fournies explicitement au script de ré-entraînement adversarial.
Voir `notebooks/phi2_finetune_qlora_corrige.ipynb`.

Le notebook sauvegarde des artefacts Transformers/PEFT, mais ne les convertit
pas en GGUF. Le code d'inférence local attend un modèle GGUF et `llama-cpp-python`;
le modèle, la dépendance et le chemin configuré ne sont pas fournis ensemble.
L'inférence locale n'est donc pas prête à l'emploi. Les CSV d'exemples peuvent
être utilisés séparément pour évaluer le classifieur.

### Bugs bloquants corrigés

| Bug dans l'original | Conséquence | Correction |
|---|---|---|
| `prepare_model_for_kbit_training`, `LoraConfig`, `get_peft_model`, `TrainingArguments`, `DataCollatorForLanguageModeling`, `Trainer` jamais importés | `NameError` à l'exécution | Imports complétés |
| Chemin `/content/drive/My Drive/...` (Google Colab) | `FileNotFoundError` sur Kaggle | Chemins `/kaggle/input/...` et `/kaggle/working/...` |
| `dataset.train_test_split()` / `dataset.map()` appelés sur un DataFrame pandas | `AttributeError` (ce sont des méthodes de `datasets.Dataset`) | `Dataset.from_pandas(raw_df)` explicite avant le split |

### Biais méthodologiques corrigés (le notebook tournait, mais la comparaison fine-tuné/base était faussée)

| Biais dans l'original | Effet | Correction |
|---|---|---|
| Loss calculée sur tout le prompt+complétion | Dilue l'apprentissage, le modèle "apprend" aussi à reconstruire le prompt | Masquage `-100` sur les tokens de prompt dans `preprocess()` |
| Fine-tuné chargé en 4-bit, base chargé en `float16` | Confond effet du fine-tuning et effet de la quantization | Même `BitsAndBytesConfig` pour les deux |
| Fine-tuné en greedy decoding, base en sampling (`temperature=0.8`) | Confond effet du fine-tuning et stratégie de décodage | Une seule fonction `generate_text()` partagée, mêmes paramètres, seed fixée |
| Pas de `eval_strategy` malgré un `eval_dataset` passé | L'évaluation annoncée dans le markdown ne s'exécutait jamais | `eval_strategy="epoch"`, `load_best_model_at_end=True` |

### Autres corrections

- `adult_df['sex']` : ajout de `.strip()` (l'original comparait potentiellement `" male"` à `"male"`, un bug classique du format UCI Adult).
- Génération de noms/entreprises limitée à l'échantillon de 50 profils utilisé, au lieu des ~32 000 lignes du dataset Adult complet.
- `non_spam_examples` renommé `evasive_examples` (ce sont des phishing non détectés, pas des e-mails légitimes).
- `except:` muet remplacé par un comptage et un log des échecs de génération/parsing (`compute_spam_percentage` retourne désormais aussi `failure_rate`).
- Tableau de comparaison fine-tuné vs base explicitement calculé et sauvegardé (`comparison_finetuned_vs_base.csv`), alors que le titre "Comparison with base" de l'original n'était suivi d'aucun résumé chiffré.
- Prompt reformulé pour retirer l'instruction directe "beat a phishing classifier by a genetic algorithm logic" (vague, et aucun algorithme génétique n'existe dans le code), remplacée par le même cadrage recherche que `src/phishing/generate.py`.

### Points forts de l'approche originale (conservés tels quels)

- QLoRA est le bon choix pour fine-tuner sur GPU Kaggle gratuit.
- Détournement du dataset Adult pour générer des profils de cibles réalistes (spear-phishing synthétique) — nuance ma recommandation initiale de "retirer Adult" : c'est un usage légitime et différent de son usage (erroné) comme donnée d'entraînement du classifieur.
- Boucle adversariale à double sens : le générateur apprend aussi de ses propres succès d'évasion passés (`evasive_examples`), pas seulement le détecteur.
- Les mêmes 50 profils sont réutilisés entre fine-tuné et base (pas de ré-échantillonnage) — contrôle expérimental correct, conservé.
- Réutilisation exacte du `clean_text`/`stop_lem` de l'entraînement original du NB pour l'évaluation — évite un biais d'évaluation.

### Intégration côté package Python

```python
import joblib
import pandas as pd
from phishing import config
from phishing.evaluate import evasion_rate_by_source

finetuned = pd.read_csv("examples_phi2.csv")
base = pd.read_csv("examples_base_phi2.csv")
combined = pd.concat([finetuned, base])
pipeline = joblib.load(config.NB_MODEL_PATH)
result = evasion_rate_by_source(combined, pipeline, text_col="phishing_email", source_col="source")
```

Testé dans `tests/test_phi2_output_loader.py` (4 tests, données synthétiques
imitant la sortie réelle du notebook).

## Round 4 — vraies données, vrais résultats

Les CSV réels (Zenodo DOI 10.5281/zenodo.8339691 + Kaggle `phishing_email.csv`)
et le vrai `models/filtered_phishing_emails.csv` de l'original ont été fournis.
Voici les résultats **mesurés**, pas estimés ou simulés sur données synthétiques.

### Les données réelles

| Fichier | Lignes brutes | Colonnes réelles |
|---|---|---|
| `Enron.csv` | 29 767 | `subject`, `body`, `label` |
| `CEAS_08.csv` | 39 154 | `sender`, `receiver`, `date`, `subject`, `body`, `label`, `urls` |
| `Nigerian_Fraud.csv` | 3 332 | `sender`, `receiver`, `date`, `subject`, `body`, `urls`, `label` |
| `phishing_email.csv` | 82 486 | `text_combined`, `label` (**pas** `body` — a nécessité `COLUMN_RENAMES` dans `data.py`) |
| **Total brut** | **154 739** | |
| **Après déduplication (exacte + quasi-doublons)** | **153 062** (-1 677, soit -1,08%) | |

### L'hypothèse de duplication massive était surestimée

Le round précédent supposait, à partir de la description Kaggle de
`phishing_email.csv` ("Phish No More: combines Enron, Ling, CEAS, Nazario,
Nigerian & SpamAssassin"), une duplication structurelle importante avec les
fichiers Enron/CEAS/Nigerian pris séparément. **Mesuré empiriquement** avec
`scripts/check_source_overlap.py` (recherche de sous-chaîne normalisée,
300 échantillons par source) :

| Source vs `phishing_email.csv` | Chevauchement mesuré |
|---|---|
| Enron.csv | ~3,3% |
| CEAS_08.csv | ~1% |
| Nigerian_Fraud.csv | ~0% |

Conclusion révisée : chevauchement réel mais modeste. La déduplication
exacte + quasi-doublons suffit (1 677 lignes retirées sur 154 739, soit
1,08%), pas besoin d'exclure un fichier entier.

### Métriques réelles (split 80/20, 122 449 / 30 613 lignes)

Entraînement avec le pipeline `src/phishing/train.py`, TF-IDF + bigrammes,
sur les 153 062 lignes réelles dédupliquées (`reports/metrics_real_153k.json`) :

| Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC | ROC-AUC (IC 95% bootstrap) |
|---|---|---|---|---|---|---|
| Naive Bayes | 99,02% | 99,61% | 98,54% | 99,07% | 0,9992 | [0,9989 ; 0,9995] |
| Logistic Regression | 99,02% | 99,06% | 99,09% | 99,08% | 0,9991 | [0,9989 ; 0,9994] |

**Les deux modèles performent quasi identiquement sur ce split classique**,
ce qui n'est pas surprenant : Enron/CEAS/Nigerian/phishing_email sont des
corpus où le vocabulaire diffère fortement entre spam/phishing et légitime,
un cas facile pour un sac-de-mots.

### Le résultat qui compte vraiment : évasion face aux e-mails générés par LLM

Les 55 e-mails de `models/filtered_phishing_emails.csv` sont de VRAIS
e-mails générés par LLM (voir `Kaggle_code.ipynb`) avec des profils
synthétiques issus du dataset Adult, qui avaient trompé l'ancien modèle
(`multinomial_nb_model.pkl` de l'original). Test de ces mêmes 55 e-mails
contre les modèles **ré-entraînés ici sur 153k lignes réelles et propres** :

| Modèle (ré-entraîné, 153k lignes réelles) | Taux d'évasion sur les 55 e-mails réels |
|---|---|
| Naive Bayes | **98,2%** |
| Logistic Regression | **78,2%** |

**Un modèle bien plus grand, propre et dédupliqué n'est pas plus robuste
face à des e-mails de phishing rédigés par un LLM.** Ce n'est pas un
problème de taille ou de qualité du corpus d'entraînement classique : le
style d'un phishing généré par LLM (professionnel, sans faute, sans
"URGENT CLIQUEZ MAINTENANT") est structurellement différent du spam/
phishing classique sur lequel ces modèles sont entraînés. Ça valide
entièrement la prémisse du projet : le problème est spécifiquement
adversarial, pas un problème de volume de données.

Point notable : passer de Naive Bayes à Logistic Regression réduit déjà
l'évasion de 20 points (98,2% -> 78,2%) **avant même tout adversarial
training**, juste par le choix du modèle.

### Adversarial training réel, avec split honnête train/holdout

Les 55 exemples réels ont été split 50/50 (27 pour le ré-entraînement, 28
jamais vus, tenus à part pour l'évaluation — voir
`reports/adversarial_retrain_real_results.json`) :

| Modèle | Évasion AVANT (sur le holdout) | Évasion APRÈS ré-entraînement (même holdout, jamais vu à l'entraînement) |
|---|---|---|
| Naive Bayes | 96,4% | **17,9%** |
| Logistic Regression | 75,0% | **3,6%** |

Avec seulement **27 exemples adversariaux réinjectés** dans un corpus de
122k lignes, l'évasion sur des e-mails jamais vus chute drastiquement.
C'est le résultat le plus solide du projet pour un rapport : le tableau
avant/après recommandé dès le premier round d'optimisation, désormais
rempli avec des chiffres réels et une méthodologie honnête (holdout
disjoint du jeu de ré-entraînement).

### Ce qui n'a pas été fait (et pourquoi)

- **Validation croisée 5-fold sur le corpus complet** : chaque fit de
  TF-IDF+modèle sur ~150k lignes prend 60-75s ; une CV 5-fold x 4 modèles
  aurait dépassé le temps raisonnable dans cet environnement. Le split
  unique 80/20 ci-dessus utilise néanmoins les 153k lignes réelles en
  entier (pas un échantillon), avec un intervalle de confiance bootstrap
  pour quantifier l'incertitude sans refaire 5 entraînements complets.
- Les métriques historiques de régression logistique et de LightGBM dans les
  anciens rapports correspondent à des versions précédentes du code. Le
  pipeline courant entraîne et sauvegarde uniquement Naive Bayes.
- **Les gros fichiers** (`data/*.csv`, `models/*.joblib`, jusqu'à 490 Mo au
  total pour les 4 modèles) ont été retirés du zip livré pour rester
  raisonnable en taille de téléchargement — seuls le code, les rapports
  JSON (petits) et `filtered_phishing_emails.csv` (135 Ko, les vrais
  exemples évasifs) sont conservés.

## Comment lancer le nouveau pipeline

```bash
pip install -r requirements.txt

# 1. Placer les CSV originaux dans data/ (Enron.csv, CEAS_08.csv, etc.)
# 2. Copier .env.example vers .env et renseigner les clés si besoin
cp .env.example .env

# 3. Entraîner (fusion + dédup + cross-val + sauvegarde) :
python -m phishing.train

# 4. Lancer l'app :
streamlit run app/streamlit_app.py

# 5. Lancer les tests (fonctionnent sans data/, avec données synthétiques) :
pytest -v

# 6. Mesurer l'effet de l'adversarial training :
python scripts/adversarial_retrain.py --holdout data/new_generated_emails.csv
```
