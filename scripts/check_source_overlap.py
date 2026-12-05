#!/usr/bin/env python3
"""
Mesure le chevauchement réel entre deux sources de corpus d'e-mails, par
recherche de sous-chaîne normalisée (robuste aux différences de
tokenisation/prétraitement entre deux versions du même e-mail, contrairement
à une simple comparaison de chaîne exacte ou de signature par mots).

Utilisé pour vérifier (plutôt que supposer depuis une description Kaggle)
si `phishing_email.csv` duplique réellement Enron/CEAS_08/Nigerian_Fraud.
Résultat mesuré sur les vrais fichiers (voir README_OPTIMISATION.md §4) :
chevauchement réel mais modeste (0 à ~3% selon la source), largement
inférieur à ce que la description "Phish No More: combines Enron, Ling,
CEAS, Nazario, Nigerian & SpamAssassin" laissait supposer.

Usage :
    python scripts/check_source_overlap.py \\
        --reference data/phishing_email.csv --reference-col text_combined \\
        --candidate data/Enron.csv --candidate-cols subject body \\
        --sample-size 300
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd


def normalize(text: str) -> str:
    """Minuscules, ne garde que lettres/chiffres/espaces, espaces compactés.
    Volontairement plus agressif qu'un simple .lower().strip() : absorbe les
    différences de ponctuation/ligne entre deux versions prétraitées
    différemment du même e-mail."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(text).lower())).strip()


def measure_overlap(
    reference_texts: pd.Series, candidate_texts: pd.Series,
    sample_size: int = 300, snippet_len: int = 80, random_state: int = 0,
) -> dict:
    """% d'exemples de `candidate_texts` dont un fragment normalisé de
    `snippet_len` caractères se retrouve tel quel dans `reference_texts`."""
    reference_blob = normalize(" |||ROW||| ".join(reference_texts.astype(str)))

    sample = candidate_texts.sample(n=min(sample_size, len(candidate_texts)), random_state=random_state)
    hits = 0
    checked = 0
    for text in sample:
        snippet = normalize(text)[:snippet_len]
        if len(snippet) < snippet_len * 0.5:  # trop court pour être un fragment fiable
            continue
        checked += 1
        if snippet in reference_blob:
            hits += 1

    rate = hits / checked if checked else 0.0
    return {"n_sampled": len(sample), "n_checked": checked, "n_hits": hits, "overlap_rate": rate}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-col", default="text_combined")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-cols", nargs="+", default=["subject", "body"])
    parser.add_argument("--sample-size", type=int, default=300)
    args = parser.parse_args()

    ref_df = pd.read_csv(args.reference)
    if args.reference_col not in ref_df.columns:
        print(f"Colonne {args.reference_col!r} absente de {args.reference} "
              f"(colonnes : {list(ref_df.columns)})", file=sys.stderr)
        sys.exit(1)

    cand_df = pd.read_csv(args.candidate)
    missing = set(args.candidate_cols) - set(cand_df.columns)
    if missing:
        print(f"Colonnes {missing} absentes de {args.candidate} "
              f"(colonnes : {list(cand_df.columns)})", file=sys.stderr)
        sys.exit(1)

    candidate_texts = cand_df[args.candidate_cols[0]].fillna("").astype(str)
    for col in args.candidate_cols[1:]:
        candidate_texts = candidate_texts + " " + cand_df[col].fillna("").astype(str)

    result = measure_overlap(ref_df[args.reference_col], candidate_texts, sample_size=args.sample_size)
    print(f"{args.candidate.name} -> {args.reference.name} : "
          f"{result['n_hits']}/{result['n_checked']} fragments retrouvés "
          f"({result['overlap_rate']:.1%} de chevauchement estimé)")


if __name__ == "__main__":
    main()
