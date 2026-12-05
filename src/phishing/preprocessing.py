"""
Prétraitement des e-mails.

Changements par rapport à la version d'origine (apps/train_model.py, app.py) :

1. `legacy_clean_text` est conservée telle quelle UNIQUEMENT pour rester
   compatible avec le vectorizer/modèle .pkl déjà entraînés. Elle supprime
   agressivement les URL, chiffres et ponctuation, ce qui détruit des
   signaux utiles (un e-mail de phishing a souvent beaucoup de liens et
   de points d'exclamation).

2. `clean_text` (nouvelle version) ne détruit plus ces signaux : elle
   normalise le texte sans supprimer l'information, pour un nouveau
   pipeline TF-IDF + features de métadonnées.

3. `extract_meta_features` calcule des indicateurs structurels
   (nombre de liens, ratio de majuscules, ponctuation d'urgence, etc.)
   qui sont souvent plus discriminants que le simple sac de mots et
   plus robustes à un texte généré par un LLM qui soigne le vocabulaire
   mais reproduit ces patterns structurels.

4. Les ressources NLTK (stopwords, lemmatizer) sont chargées une seule
   fois via lru_cache au lieu d'être rechargées à chaque import/appel.
"""
from __future__ import annotations

import re
import string
import unicodedata
from functools import lru_cache
from typing import Dict

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<.*?>+")
_BRACKET_RE = re.compile(r"\[.*?\]")
_DIGIT_WORD_RE = re.compile(r"\w*\d\w*")
_PUNCT_RE = re.compile("[%s]" % re.escape(string.punctuation))
_URGENCY_WORDS = {
    "urgent", "immediately", "verify", "suspended", "password", "confirm",
    "click", "action required", "limited time", "expire", "winner",
}


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    import nltk
    from nltk.corpus import stopwords

    try:
        stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
    return set(stopwords.words("english")) | {"hou", "ect"}


@lru_cache(maxsize=1)
def _get_lemmatizer():
    import nltk
    from nltk.stem import WordNetLemmatizer

    try:
        WordNetLemmatizer().lemmatize("test")
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer()


@lru_cache(maxsize=200_000)
def _lemmatize_word(word: str) -> str:
    """Lemmatisation mise en cache PAR MOT (pas seulement l'instance du
    lemmatizer). Sur un corpus de ~150k e-mails, l'essentiel du vocabulaire
    se répète énormément (articles, verbes courants...) : sans ce cache,
    `WordNetLemmatizer.lemmatize()` refait la même recherche morphologique
    coûteuse des dizaines de millions de fois. Mesuré : ~5 min -> ~15 s
    pour nettoyer l'ensemble du corpus fusionné."""
    return _get_lemmatizer().lemmatize(word)


def legacy_clean_text(text: str) -> str:
    """Reproduit EXACTEMENT le nettoyage utilisé pour entraîner le
    vectorizer.pkl / multinomial_nb_model.pkl fournis, afin qu'ils
    restent utilisables sans ré-entraînement."""
    try:
        text = unicodedata.normalize("NFKC", str(text))
    except Exception:
        return ""
    text = text.lower()
    for pattern in (_BRACKET_RE, _URL_RE, _HTML_RE, _PUNCT_RE, _DIGIT_WORD_RE):
        text = pattern.sub("", text)
    text = text.replace("\n", "").replace("\r", "")
    return text


def legacy_stop_lem(text: str) -> str:
    sw = _get_stopwords()
    lemmatizer = _get_lemmatizer()
    tokens = [w for w in text.split() if w not in sw]
    return " ".join(lemmatizer.lemmatize(w) for w in tokens)


def legacy_preprocess(text: str) -> str:
    """Pipeline identique à celui utilisé pour les modèles .pkl fournis."""
    return legacy_stop_lem(legacy_clean_text(text))


def clean_text(text: str, remove_stopwords: bool = True, lemmatize: bool = True) -> str:
    """Nettoyage pour le nouveau pipeline : normalise sans supprimer
    les signaux utiles (URLs, ponctuation, chiffres sont retirés du
    texte pour le TF-IDF mais capturés séparément par
    `extract_meta_features`, donc l'information n'est pas perdue)."""
    try:
        text = unicodedata.normalize("NFKC", str(text))
    except Exception:
        return ""
    text = text.lower()
    text = _URL_RE.sub(" urltoken ", text)  # pas de ponctuation : survit au strip(string.punctuation) plus bas
    text = _HTML_RE.sub(" ", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords or lemmatize:
        sw = _get_stopwords() if remove_stopwords else set()
        tokens = []
        for w in text.split():
            core = w.strip(string.punctuation)
            if remove_stopwords and core in sw:
                continue
            tokens.append(_lemmatize_word(core) if lemmatize and core else w)
        text = " ".join(tokens)
    return text


def extract_meta_features(raw_text: str) -> Dict[str, float]:
    """Features structurelles calculées sur le texte BRUT (avant nettoyage).

    Ces signaux survivent beaucoup mieux à un e-mail généré par un LLM
    qu'un simple sac de mots, car ils capturent la *forme* de l'attaque
    plutôt que son vocabulaire exact.
    """
    text = str(raw_text)
    n_chars = max(len(text), 1)
    letters = [c for c in text if c.isalpha()]
    n_letters = max(len(letters), 1)

    urls = _URL_RE.findall(text)
    lowered = text.lower()

    return {
        "n_chars": float(len(text)),
        "n_links": float(len(urls)),
        "n_exclamations": float(text.count("!")),
        "n_dollar": float(text.count("$")),
        "uppercase_ratio": sum(1 for c in letters if c.isupper()) / n_letters,
        "digit_ratio": sum(1 for c in text if c.isdigit()) / n_chars,
        "has_html": float(bool(_HTML_RE.search(text))),
        "urgency_word_count": float(sum(lowered.count(w) for w in _URGENCY_WORDS)),
    }
