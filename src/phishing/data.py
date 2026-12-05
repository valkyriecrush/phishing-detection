"""
Chargement et préparation des données.

Changements par rapport à l'original :
- `adult_data.csv` n'est plus fusionné (c'est un dataset tabulaire de
  revenus, pas des e-mails).
- Déduplication explicite sur le corps de l'e-mail : Enron/CEAS/Nigerian
  Fraud partagent des doublons qui gonflent artificiellement les scores
  si le split train/test en recopie des exemplaires des deux côtés.
- Le split train/test est fait AVANT toute vectorisation (c'était déjà
  correct dans apps/train_model.py, on le garde et on le rend explicite
  et testable dans une fonction dédiée).
- Vérification du déséquilibre des classes avec un avertissement.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {"body", "label"}

# Schémas réels mesurés sur les fichiers Zenodo (DOI 10.5281/zenodo.8339691,
# Champa et al.) + Kaggle (Naser Abdullah Alam) une fois les vrais CSV en
# main : la plupart exposent `body`/`label` directement (+ `subject`,
# `sender`, `receiver`, `date`, `urls` selon le fichier), SAUF
# `phishing_email.csv` qui utilise `text_combined` (déjà la concaténation
# prétraitée de sujet+corps) à la place de `body`. On harmonise ici plutôt
# que de supposer un schéma uniforme.
COLUMN_RENAMES = {
    "phishing_email.csv": {"text_combined": "body"},
}

# Hypothèse initiale invalidée empiriquement (voir
# scripts/check_source_overlap.py et README_OPTIMISATION.md §"Round 4") :
# la description Kaggle de `phishing_email.csv` ("Phish No More: combines
# Enron, Ling, CEAS, Nazario, Nigerian & SpamAssassin") suggérait une
# duplication massive avec les fichiers pris séparément. Mesuré sur les
# vrais fichiers (recherche de sous-chaîne normalisée sur un échantillon) :
# chevauchement réel mais MODESTE, de l'ordre de 0 à 3% selon la source
# (~3,3% pour Enron, ~1% pour CEAS_08, ~0% pour Nigerian_Fraud sur un
# échantillon de quelques centaines de lignes chacun). Conclusion révisée :
# pas d'exclusion de fichier nécessaire, la déduplication exacte + quasi-
# doublons dans `clean_and_dedupe()` suffit à absorber ce chevauchement
# résiduel sans perdre les ~97%+ de contenu réellement non dupliqué.
KNOWN_OVERLAPPING_SOURCES = {
    "phishing_email.csv": {"Enron.csv", "CEAS_08.csv", "Nigerian_Fraud.csv"},
}


def load_raw_datasets(data_dir: Path = config.DATA_DIR) -> pd.DataFrame:
    """Charge et concatène les CSV listés dans config.DATASET_FILES.

    Chaque fichier doit exposer (après harmonisation côté source) une
    colonne `body` (texte de l'e-mail) et `label` (0 = légitime, 1 = phishing).
    Les fichiers manquants sont ignorés avec un avertissement plutôt que
    de faire planter tout le pipeline.
    """
    frames = []
    for filename in config.DATASET_FILES:
        path = data_dir / filename
        if not path.exists():
            logger.warning("Dataset introuvable, ignoré : %s", path)
            continue
        df = pd.read_csv(path)
        if filename in COLUMN_RENAMES:
            df = df.rename(columns=COLUMN_RENAMES[filename])
        missing = REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(
                f"{path.name} : colonnes manquantes {missing}. "
                f"Harmonise les colonnes source avant la fusion (voir COLUMN_RENAMES)."
            )
        df["source_file"] = filename
        frames.append(df[["body", "label", "source_file"]])

    if not frames:
        raise FileNotFoundError(
            f"Aucun dataset trouvé dans {data_dir}. "
            f"Attendu un sous-ensemble de {config.DATASET_FILES}."
        )

    loaded = {df["source_file"].iloc[0] for df in frames}
    for merged_source, components in KNOWN_OVERLAPPING_SOURCES.items():
        overlap = loaded & components
        if merged_source in loaded and overlap:
            logger.warning(
                "%s partage un chevauchement MESURÉ (pas seulement supposé) avec "
                "%s — de l'ordre de 0 à 3%% selon la source d'après "
                "scripts/check_source_overlap.py, donc modeste, pas une duplication "
                "massive malgré ce que suggère la description Kaggle de cette source. "
                "clean_and_dedupe() (dédup exacte + quasi-doublons) absorbe ce "
                "chevauchement résiduel sans qu'il soit nécessaire d'exclure un fichier entier.",
                merged_source, sorted(overlap),
            )

    return pd.concat(frames, ignore_index=True)


def _normalized_dedup_key(text: str) -> str:
    """Clé normalisée (minuscules, espaces compactés) pour attraper les
    quasi-doublons entre deux versions du même e-mail (ex: `phishing_email.csv`
    qui contient déjà une copie d'Enron/CEAS/Nigerian, potentiellement avec un
    encodage ou des espaces légèrement différents de la version standalone)."""
    return " ".join(str(text).lower().split())


def clean_and_dedupe(df: pd.DataFrame, near_dedupe: bool = True) -> pd.DataFrame:
    """Retire les lignes vides, les doublons exacts, et (par défaut) les
    quasi-doublons de corps d'e-mail (voir KNOWN_OVERLAPPING_SOURCES)."""
    before = len(df)
    df = df.dropna(subset=["body", "label"]).copy()
    df["body"] = df["body"].astype(str).str.strip()
    df = df[df["body"].str.len() > 0]
    df = df.drop_duplicates(subset=["body"])
    after_exact = len(df)

    if near_dedupe:
        df["_dedup_key"] = df["body"].map(_normalized_dedup_key)
        df = df.drop_duplicates(subset=["_dedup_key"]).drop(columns="_dedup_key")

    df["label"] = df["label"].astype(int)
    after = len(df)
    logger.info(
        "Déduplication : %d -> %d lignes (-%d exacts/vides, -%d quasi-doublons supplémentaires)",
        before, after, before - after_exact, after_exact - after,
    )

    counts = df["label"].value_counts(normalize=True)
    if counts.min() < 0.3:
        logger.warning(
            "Classes déséquilibrées (%.1f%% / %.1f%%). "
            "Envisager class_weight='balanced' ou un ré-échantillonnage.",
            counts.min() * 100, counts.max() * 100,
        )
    return df.reset_index(drop=True)


def build_merged_dataset(save: bool = True) -> pd.DataFrame:
    df = load_raw_datasets()
    df = clean_and_dedupe(df)
    if save:
        df.to_csv(config.MERGED_DATA_PATH, index=False)
        logger.info("Dataset fusionné sauvegardé : %s (%d lignes)", config.MERGED_DATA_PATH, len(df))
    return df


def load_email_texts(path: Path) -> list[str]:
    """Charge des corps d'e-mails depuis un CSV avec une colonne de texte reconnue."""
    df = pd.read_csv(path)
    text_column = next(
        (name for name in ("email", "body", "phishing_email") if name in df.columns),
        None,
    )
    if text_column is None:
        raise ValueError(
            f"{path.name} doit contenir une colonne 'email', 'body' ou 'phishing_email'; "
            f"colonnes trouvées : {df.columns.tolist()}"
        )

    texts = df[text_column].dropna().astype(str).str.strip()
    texts = texts[texts.ne("")]
    if texts.empty:
        raise ValueError(f"{path.name} ne contient aucun e-mail non vide.")
    if texts.str.fullmatch(r"[^@\s]+@[^@\s]+").all():
        raise ValueError(
            f"La colonne '{text_column}' de {path.name} contient des adresses, "
            "pas des corps d'e-mails."
        )
    return texts.tolist()


def train_test_split_safe(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split stratifié. Fait AVANT tout fit de vectorizer pour éviter
    toute fuite d'information du test vers le train (le vocabulaire
    TF-IDF ne doit être appris que sur x_train)."""
    x_train, x_test, y_train, y_test = train_test_split(
        df["body"], df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["label"],
    )
    return x_train, x_test, y_train, y_test


def train_test_split_by_source(
    df: pd.DataFrame, held_out_sources: list[str],
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Split par SOURCE plutôt qu'aléatoire : un ou plusieurs datasets
    entiers (ex: "Nigerian_Fraud.csv") sont réservés au test.

    Cette fonction optionnelle mesure la généralisation à des sources
    entièrement absentes de l'entraînement. Le pipeline d'entraînement
    standard utilise encore un split aléatoire stratifié. Pour calculer
    le ROC-AUC sur ce split, la source réservée au test doit contenir les
    deux classes.
    """
    if "source_file" not in df.columns:
        raise ValueError("train_test_split_by_source nécessite la colonne 'source_file' "
                          "(produite par load_raw_datasets/build_merged_dataset).")
    missing = set(held_out_sources) - set(df["source_file"].unique())
    if missing:
        raise ValueError(f"Sources inconnues : {missing}. Disponibles : {df['source_file'].unique().tolist()}")

    test_mask = df["source_file"].isin(held_out_sources)
    train_df, test_df = df[~test_mask], df[test_mask]
    logger.info("Split par source : train=%d lignes (sources %s), test=%d lignes (sources %s)",
                len(train_df), sorted(train_df["source_file"].unique()),
                len(test_df), held_out_sources)
    return train_df["body"], test_df["body"], train_df["label"], test_df["label"]


def rebalance(
    x: pd.Series, y: pd.Series, strategy: str = "undersample", random_state: int = config.RANDOM_STATE,
) -> Tuple[pd.Series, pd.Series]:
    """Sous-échantillonne la classe majoritaire d'un corpus texte déséquilibré.

    - "undersample" : sous-échantillonne la classe majoritaire (rapide,
      aucune dépendance supplémentaire, perd de l'information).

    SMOTE n'est pas pris en charge ici : il nécessite une matrice de
    features numériques et non des textes bruts.
    """
    if strategy != "undersample":
        if strategy == "smote":
            raise ValueError(
                "SMOTE ne peut pas être appliqué au texte brut; vectorisez les textes "
                "et appliquez SMOTE dans un pipeline numérique dédié."
            )
        raise ValueError(f"Stratégie de rééquilibrage inconnue : {strategy!r}. "
                         "Choisir 'undersample'.")

    df = pd.DataFrame({"body": x, "label": y})
    counts = df["label"].value_counts()
    if counts.min() / counts.max() > 0.9:
        logger.info("Classes déjà équilibrées (ratio %.2f), rebalance ignoré.", counts.min() / counts.max())
        return x, y

    minority_label = counts.idxmin()
    n_minority = counts.min()
    balanced = pd.concat([
        df[df["label"] == minority_label],
        df[df["label"] != minority_label].sample(n=n_minority, random_state=random_state),
    ]).sample(frac=1, random_state=random_state)  # mélange
    logger.info("Rééquilibrage (undersample) : %d -> %d lignes", len(df), len(balanced))
    return balanced["body"], balanced["label"]
