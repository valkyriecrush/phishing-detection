"""
Signal complémentaire : "ce texte a-t-il des caractéristiques stylistiques
d'un texte généré par LLM ?"

Recommandation appliquée : "Détection de texte généré par IA comme signal
complémentaire (perplexité, classifieur dédié)."

Limite assumée honnêtement : une vraie détection par perplexité nécessite
de faire tourner un modèle de langage (GPT-2 ou équivalent) sur chaque
e-mail, ce qui est coûteux et hors du scope d'une optimisation du
pipeline existant. Ce module fournit à la place un score heuristique basé
sur des statistiques stylométriques connues pour différer entre texte
humain et texte LLM (régularité lexicale, longueur de phrase, diversité
du vocabulaire). C'est un signal FAIBLE et BRUITÉ, à combiner avec
d'autres features — jamais à utiliser seul comme verdict.

Pour une vraie détection par perplexité, voir par exemple la bibliothèque
`detectgpt` ou charger un petit modèle GPT-2 via `transformers` et
calculer la perplexité moyenne par token ; non inclus ici pour rester
dans le budget raisonnable de cette passe d'optimisation.
"""
from __future__ import annotations

import re
import statistics
from typing import Dict

_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+\s+")
_WORD_RE = re.compile(r"\b\w+\b")


def stylometric_features(text: str) -> Dict[str, float]:
    text = str(text)
    sentences = [s for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    words = _WORD_RE.findall(text.lower())

    if not words:
        return {
            "avg_sentence_len_words": 0.0, "sentence_len_std": 0.0,
            "type_token_ratio": 0.0, "avg_word_len": 0.0,
        }

    sentence_lengths = [len(_WORD_RE.findall(s)) for s in sentences] or [len(words)]

    return {
        "avg_sentence_len_words": statistics.mean(sentence_lengths),
        # un texte LLM a souvent des phrases de longueur très régulière
        "sentence_len_std": statistics.pstdev(sentence_lengths) if len(sentence_lengths) > 1 else 0.0,
        # un texte LLM tend vers une diversité lexicale plus uniforme
        "type_token_ratio": len(set(words)) / len(words),
        "avg_word_len": statistics.mean(len(w) for w in words),
    }


def ai_generated_likelihood(text: str) -> float:
    """Score heuristique dans [0, 1]. PAS une probabilité calibrée —
    seulement un indicateur relatif : plus proche de 1 = style plus
    "régulier"/"lisse", statistiquement plus fréquent dans un texte LLM
    que dans un e-mail humain spontané (fautes, ruptures de syntaxe,
    longueurs de phrase irrégulières).
    """
    feats = stylometric_features(text)
    if feats["avg_sentence_len_words"] == 0:
        return 0.5  # pas assez de signal, score neutre

    # faible variance de longueur de phrase -> score plus élevé
    regularity = 1.0 / (1.0 + feats["sentence_len_std"])
    # ratio type-token élevé mais pas extrême (un TTR trop bas = répétitif,
    # trop haut = texte très court) -> on pénalise les deux extrêmes
    ttr = feats["type_token_ratio"]
    ttr_score = 1.0 - abs(ttr - 0.6) if ttr else 0.0

    score = 0.6 * regularity + 0.4 * max(ttr_score, 0.0)
    return max(0.0, min(1.0, score))
