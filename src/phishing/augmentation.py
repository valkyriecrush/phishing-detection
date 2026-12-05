"""
Augmentation de données pour la robustesse du classifieur.

Recommandation appliquée : "Augmentation de données : paraphrases,
substitutions de synonymes, fautes de frappe, pour que le modèle ne
dépende pas de mots-clés précis." L'objectif est de réduire la
dépendance du modèle à des tokens exacts ("verify", "urgent"...) qu'un
attaquant — humain ou LLM — peut trivialement reformuler.

Limite assumée : ce ne sont pas de vraies paraphrases générées par LLM
(ça, c'est le rôle de generate.py), mais des perturbations légères et
rapides, sans coût d'API, qui augmentent la variance lexicale du jeu
d'entraînement.
"""
from __future__ import annotations

import logging
import random
import string
from functools import lru_cache
from typing import List

logger = logging.getLogger(__name__)

_QWERTY_NEIGHBORS = {
    "a": "qsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr",
    "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb", "i": "ujko", "j": "huikmn",
    "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx",
}


@lru_cache(maxsize=1)
def _wordnet_available() -> bool:
    try:
        import nltk
        from nltk.corpus import wordnet

        wordnet.synsets("test")
        return True
    except LookupError:
        try:
            import nltk

            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            return True
        except Exception:
            logger.warning("WordNet indisponible : substitution de synonymes désactivée.")
            return False


def _get_synonym(word: str) -> str | None:
    from nltk.corpus import wordnet

    synsets = wordnet.synsets(word)
    candidates = {
        lemma.name().replace("_", " ")
        for syn in synsets
        for lemma in syn.lemmas()
        if lemma.name().lower() != word.lower()
    }
    return random.choice(list(candidates)) if candidates else None


def synonym_substitution(text: str, p: float = 0.15, rng: random.Random | None = None) -> str:
    """Remplace chaque mot alphabétique par un synonyme WordNet avec
    probabilité `p`. Ponctuation et mots courts (<4 lettres) préservés
    pour ne pas abîmer la structure de la phrase."""
    rng = rng or random
    if not _wordnet_available():
        return text
    tokens = text.split()
    out = []
    for tok in tokens:
        core = tok.strip(string.punctuation)
        if len(core) >= 4 and core.isalpha() and rng.random() < p:
            syn = _get_synonym(core.lower())
            out.append(tok.replace(core, syn) if syn else tok)
        else:
            out.append(tok)
    return " ".join(out)


def inject_typos(text: str, p: float = 0.05, rng: random.Random | None = None) -> str:
    """Simule des fautes de frappe réalistes (touche voisine sur clavier
    QWERTY) sur une fraction des caractères alphabétiques, pour que le
    modèle ne mémorise pas des tokens exacts comme signature de phishing."""
    rng = rng or random
    chars = list(text)
    for i, c in enumerate(chars):
        lower = c.lower()
        if lower in _QWERTY_NEIGHBORS and rng.random() < p:
            neighbor = rng.choice(_QWERTY_NEIGHBORS[lower])
            chars[i] = neighbor.upper() if c.isupper() else neighbor
    return "".join(chars)


def augment_corpus(texts: List[str], labels: List[int], factor: int = 1,
                    synonym_p: float = 0.15, typo_p: float = 0.03,
                    random_state: int = 42) -> tuple[List[str], List[int]]:
    """Génère `factor` versions augmentées de chaque exemple et les
    ajoute au corpus original (qui est conservé intact)."""
    rng = random.Random(random_state)
    aug_texts, aug_labels = list(texts), list(labels)
    for _ in range(factor):
        for text, label in zip(texts, labels):
            variant = synonym_substitution(text, p=synonym_p, rng=rng)
            variant = inject_typos(variant, p=typo_p, rng=rng)
            aug_texts.append(variant)
            aug_labels.append(label)
    logger.info("Augmentation : %d -> %d exemples (facteur %d)", len(texts), len(aug_texts), factor)
    return aug_texts, aug_labels
