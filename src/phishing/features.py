"""Indicateurs structurels non négatifs pour le pipeline Naive Bayes."""
from __future__ import annotations

import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .preprocessing import extract_meta_features

_HEURISTIC_TERMS = {
    "urgency": (
        "urgent", "immediately", "action required", "limited time",
        "asap", "urgente", "inmediatamente", "acción requerida",
        "tiempo limitado", "de inmediato", "urgent", "immédiatement",
        "action requise", "dans les plus brefs délais", "temps limité",
    ),
    "credentials": (
        "password", "passcode", "verify", "login", "sign in", "account",
        "credentials", "identity", "confirm", "contraseña", "clave",
        "verifica", "inicia sesión", "cuenta", "credenciales", "identidad",
        "confirma", "mot de passe", "code d'accès", "vérifiez",
        "connectez-vous", "compte", "identifiants", "confirmez",
    ),
    "financial": (
        "payment", "invoice", "card", "bank", "gift", "prize", "winner",
        "refund", "wire", "money", "pago", "factura", "tarjeta", "banco",
        "regalo", "premio", "ganador", "reembolso", "dinero",
        "paiement", "facture", "carte bancaire", "banque", "cadeau",
        "prix", "gagnant", "remboursement", "argent",
    ),
    "threats": (
        "suspended", "deleted", "blocked", "expire", "expired",
        "final notice", "security alert", "unusual activity",
        "suspendida", "eliminada", "bloqueada", "caduca", "vencida",
        "aviso final", "alerta de seguridad", "actividad inusual",
        "suspendu", "supprimé", "bloqué", "expire", "avis final",
        "alerte de sécurité", "activité inhabituelle",
    ),
    "imperatives": (
        "click", "open", "download", "submit", "act now", "respond",
        "update", "claim", "haz clic", "abre", "descarga", "envía",
        "actúa ahora", "responde", "actualiza", "reclama", "cliquez",
        "ouvrez", "téléchargez", "envoyez", "agissez maintenant",
        "répondez", "mettez à jour", "réclamez",
    ),
}

_SUSPICIOUS_DOMAINS = (
    ".tk", ".ml", ".ga", ".cf", ".xyz", ".top",
    "bit.ly", "tinyurl", "fake-", "evil-", "phish",
)

META_FEATURE_NAMES = [
    "short_message", "long_message", "has_url", "multiple_urls",
    "has_exclamation", "has_dollar", "high_uppercase_ratio",
    "has_many_digits", "has_html", "has_urgency_words",
    "urgency_score", "credential_request_score", "financial_lure_score",
    "threat_score", "imperative_score", "exclamation_intensity",
    "suspicious_url_score", "html_link_score",
    "url_credential_combo", "urgency_url_combo", "threat_urgency_combo",
    "financial_url_combo",
]


class MetaFeaturesExtractor(BaseEstimator, TransformerMixin):
    """Transforme les e-mails en signaux structurels et heuristiques bornés.

    Ces signaux sont des caractéristiques apprises par Naive Bayes, pas
    des règles qui décident seules si un e-mail est frauduleux.
    Stateless (pas de `fit` réel),
    donc safe à utiliser dans un `Pipeline`/`FeatureUnion` sans risque
    de fuite train/test."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            raw_text = str(text)
            features = extract_meta_features(raw_text)
            lowered = raw_text.lower()
            term_counts = {
                category: sum(
                    len(re.findall(r"(?<!\w)" + re.escape(term).replace(r"\ ", r"\s+") + r"(?!\w)", lowered))
                    for term in terms
                )
                for category, terms in _HEURISTIC_TERMS.items()
            }
            urgency_score = max(features["urgency_word_count"], term_counts["urgency"])
            credential_score = term_counts["credentials"]
            financial_score = term_counts["financial"]
            threat_score = term_counts["threats"]
            imperative_score = term_counts["imperatives"]
            suspicious_url_score = sum(lowered.count(domain) for domain in _SUSPICIOUS_DOMAINS)
            has_url = features["n_links"] > 0
            has_urgency = urgency_score > 0
            has_threat = threat_score > 0
            html_link_score = 1 if features["has_html"] and features["n_links"] > 0 else 0

            rows.append([
                features["n_chars"] < 100,
                features["n_chars"] > 1500,
                features["n_links"] > 0,
                features["n_links"] > 1,
                features["n_exclamations"] > 0,
                features["n_dollar"] > 0,
                features["uppercase_ratio"] >= 0.2,
                features["digit_ratio"] >= 0.03,
                features["has_html"] > 0,
                has_urgency,
                min(urgency_score / 3.0, 1.0),
                min(credential_score / 3.0, 1.0),
                min(financial_score / 3.0, 1.0),
                min(threat_score / 2.0, 1.0),
                min(imperative_score / 3.0, 1.0),
                min(features["n_exclamations"] / 3.0, 1.0),
                min(suspicious_url_score / 2.0, 1.0),
                html_link_score,
                float(has_url and credential_score > 0),
                float(has_url and has_urgency),
                float(has_threat and has_urgency),
                float(has_url and financial_score > 0),
            ])
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(META_FEATURE_NAMES)
