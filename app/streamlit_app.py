"""Application Streamlit de détection et génération locale avec Phi-2."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing import config, generate  # noqa: E402
from phishing.preprocessing import legacy_preprocess  # noqa: E402

st.set_page_config(page_title="Détection & Génération de Phishing", page_icon="🔍", layout="wide")

# ----------------------------------------------------------------------
# CHARGEMENT DU MODÈLE
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Chargement du modèle de détection…")
def load_model_and_vectorizer():
    """Charge le modèle NB final."""
    if config.NB_MODEL_PATH.exists():
        pipeline = joblib.load(config.NB_MODEL_PATH)
        return pipeline, None

    legacy_vectorizer = config.MODELS_DIR / "vectorizer.pkl"
    legacy_model = config.MODELS_DIR / "multinomial_nb_model.pkl"
    if legacy_vectorizer.exists() and legacy_model.exists():
        import pickle
        with open(legacy_vectorizer, "rb") as f:
            vect = pickle.load(f)
        with open(legacy_model, "rb") as f:
            model = pickle.load(f)
        return model, vect

    return None, None

def predict_nb(text: str, pipeline_or_model, vectorizer) -> tuple[str, float]:
    if vectorizer is None:
        proba = pipeline_or_model.predict_proba([text])[0][1]
    else:
        cleaned = legacy_preprocess(text)
        vec = vectorizer.transform([cleaned])
        proba = pipeline_or_model.predict_proba(vec)[0][1]
    label = "Phishing" if proba >= 0.5 else "Légitime"
    return label, proba * 100

def explain_nb(text: str, model, vectorizer) -> list[tuple[str, float]]:
    """Calcule le résumé par familles de signaux."""
    if vectorizer is None:
        if not hasattr(model, "named_steps"):
            return []

        features = model.named_steps.get("features")
        classifier = model.named_steps.get("clf")
        if features is None or classifier is None or not hasattr(classifier, "feature_log_prob_"):
            return []

        transformed = features.transform([text])
        values = transformed[0]
        if hasattr(values, "toarray"):
            values = values.toarray().ravel()
        else:
            values = values.ravel()
        contributions = values * (
            classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
        )
        feature_names = features.get_feature_names_out()
        heuristic_groups = {
            "Pression ou urgence": {
                "has_urgency_words", "urgency_score", "threat_score",
                "threat_urgency_combo", "urgency_url_combo",
            },
            "Demande liée au compte ou aux identifiants": {
                "credential_request_score", "url_credential_combo",
            },
            "Contexte financier": {
                "financial_lure_score", "financial_url_combo", "has_dollar",
            },
            "Liens ou contenu intégré": {
                "has_url", "multiple_urls", "suspicious_url_score",
                "html_link_score", "has_html",
            },
            "Mise en forme du message": {
                "short_message", "long_message", "has_exclamation",
                "high_uppercase_ratio", "has_many_digits", "exclamation_intensity",
            },
            "Appel à l’action": {"imperative_score"},
        }
        grouped_scores = {
            "Base statistique": 0.0,
            "Motifs de mots": 0.0,
            "Motifs de caractères": 0.0,
        }
        grouped_scores.update({name: 0.0 for name in heuristic_groups})
        if hasattr(classifier, "class_log_prior_"):
            grouped_scores["Base statistique"] = float(
                classifier.class_log_prior_[1] - classifier.class_log_prior_[0]
            )

        for index, feature_name in enumerate(feature_names):
            component, separator, feature_name = feature_name.partition("__")
            if not separator:
                continue
            if component in ("word_tfidf", "char_tfidf"):
                group_name = (
                    "Motifs de mots"
                    if component == "word_tfidf"
                    else "Motifs de caractères"
                )
                grouped_scores[group_name] += float(contributions[index])
                continue
            if component != "heuristics":
                continue
            for group_name, group_features in heuristic_groups.items():
                if feature_name in group_features:
                    grouped_scores[group_name] += float(contributions[index])
                    break

        return sorted(
            grouped_scores.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )

    if not hasattr(model, "feature_log_prob_"):
        return []
    cleaned = legacy_preprocess(text)
    vec = vectorizer.transform([cleaned])
    indices = vec.nonzero()[1]
    if len(indices) == 0:
        return []
    feature_names = vectorizer.get_feature_names_out()
    weights = model.feature_log_prob_[1, indices] - model.feature_log_prob_[0, indices]
    pairs = sorted(zip((feature_names[i] for i in indices), weights), key=lambda p: -p[1])
    return pairs[:8]


def get_detailed_contributions(text: str, model) -> pd.DataFrame:
    """Extrait les tokens et les traduit en langage compréhensible pour l'utilisateur."""
    if not hasattr(model, "named_steps") or "features" not in model.named_steps:
        return pd.DataFrame()

    features = model.named_steps["features"]
    classifier = model.named_steps["clf"]

    if not hasattr(classifier, "feature_log_prob_"):
        return pd.DataFrame()

    transformed = features.transform([text])
    values = transformed.toarray().ravel() if hasattr(transformed, "toarray") else transformed.ravel()
    log_odds = classifier.feature_log_prob_[1] - classifier.feature_log_prob_[0]
    feature_names = features.get_feature_names_out()
    
    # --- LE DICTIONNAIRE DE TRADUCTION ---
    # On associe le nom technique à une explication claire
    TRADUCTION_REGLES = {
        "has_url": "Contient un lien hypertexte",
        "multiple_urls": "Contient plusieurs liens",
        "has_html": "Contient du code HTML (mise en forme)",
        "html_link_score": "Lien caché dans du code HTML",
        "suspicious_url_score": "Lien avec un domaine suspect",
        "url_token": "Adresse URL présente dans le texte",
        "urltoken": "Adresse URL présente dans le texte",
        
        "financial_lure_score": "Vocabulaire financier (banque, argent...)",
        "financial_url_combo": "Vocabulaire financier + Lien",
        "has_dollar": "Symbole dollar ($)",
        
        "has_urgency_words": "Utilise des mots d'urgence",
        "urgency_score": "Forte pression temporelle",
        "threat_score": "Mots de menace (suspendu, bloqué...)",
        "threat_urgency_combo": "Menace combinée à de l'urgence",
        "urgency_url_combo": "Urgence combinée à un lien",
        
        "credential_request_score": "Demande d'identifiants / mot de passe",
        "url_credential_combo": "Lien + Demande d'identifiants",
        
        "imperative_score": "Ordres / Appels à l'action (cliquez...)",
        
        "short_message": "Message très court",
        "long_message": "Message très long",
        "has_exclamation": "Points d'exclamation (!)",
        "high_uppercase_ratio": "Beaucoup de MAJUSCULES",
        "has_many_digits": "Beaucoup de chiffres",
        "exclamation_intensity": "Usage excessif de '!'",
    }

    data = []
    for name, val, weight in zip(feature_names, values, log_odds):
        if val > 0:
            contribution = val * weight
            parts = name.split("__", 1) 
            source = parts[0] if len(parts) > 1 else "autre"
            raw_token = parts[1] if len(parts) > 1 else name
            
            # --- TRADUCTION ICI ---
            if source == "word_tfidf":
                categorie = "Mot trouvé dans le texte"
                token_affiche = f"« {raw_token} »"  # On met le mot entre guillemets
            elif source == "char_tfidf":
                categorie = "Bout de mot (Caractères)"
                token_affiche = raw_token
            else:
                categorie = "Signal d'alerte (Règle)"
                # On cherche la traduction, sinon on affiche le nom brut
                token_affiche = TRADUCTION_REGLES.get(raw_token, raw_token)

            data.append({
                "Catégorie": categorie,
                "Explication": token_affiche,
                "Impact Final": round(float(contribution), 4)
            })

    df = pd.DataFrame(data)
    if not df.empty:
        df["Abs_Impact"] = df["Impact Final"].abs()
        df = df.sort_values(by="Abs_Impact", ascending=False).drop(columns=["Abs_Impact"])
    return df

# ----------------------------------------------------------------------
# INTERFACE PRINCIPALE
# ----------------------------------------------------------------------
st.title("🔍 Détection & Génération d'E-mails de Phishing")
st.caption("Projet de recherche en cybersécurité — usage académique uniquement.")

tab_detect, tab_gen_individual, tab_gen_group = st.tabs(
    ["🔎 Détection", "✍️ Génération individuelle", "👥 Génération de groupe"]
)

# --- ONGLET 1 : DÉTECTION ---
with tab_detect:
    model, vectorizer = load_model_and_vectorizer()
    email_input = st.text_area("Collez le contenu de l'e-mail ici", height=200)

    if st.button("Analyser l'e-mail", type="primary"):
        if not email_input.strip():
            st.warning("Veuillez entrer un e-mail.")
        else:
            if model is None:
                st.error("Aucun modèle trouvé. Lancez d'abord l'entraînement.")
            else:
                label, proba = predict_nb(email_input, model, vectorizer)
                color = "🔴" if label == "Phishing" else "🟢"
                st.markdown(f"### {color} {label} ({proba:.1f}% de confiance phishing)")

                explanation = explain_nb(email_input, model, vectorizer)
                
                if vectorizer is None:
                    st.markdown("---")
                    col1, col2 = st.columns(2)
                    
                    phishing_factors = [name for name, score in explanation if score > 0][:4]
                    legitimate_factors = [name for name, score in explanation if score < 0][:4]
                    
                    with col1:
                        st.markdown("#### 🚨 Facteurs vers « Phishing »")
                        if phishing_factors:
                            for f in phishing_factors: st.info(f)
                        else:
                            st.write("Aucun signal fort détecté.")
                            
                    with col2:
                        st.markdown("#### 🛡️ Facteurs vers « Légitime »")
                        if legitimate_factors:
                            for f in legitimate_factors: st.success(f)
                        else:
                            st.write("Aucun signal fort détecté.")

                # --- NOUVEAU : Analyse technique détaillée (Tokens & Poids) ---
                st.markdown("---")
                st.subheader("🔬 Rayons X : Analyse des Tokens & Poids Mathématiques")
                st.write("Voici exactement les éléments du texte que le classifieur a extraits, et comment ils ont influencé la décision.")
                
                df_contrib = get_detailed_contributions(email_input, model)
                
                if not df_contrib.empty:
                    st.dataframe(
                        df_contrib,
                        column_config={
                            "Origine": st.column_config.TextColumn("Origine (Pipeline)"),
                            "Token / Règle": st.column_config.TextColumn("Token / Règle extraite"),
                            "Présence (TF-IDF)": st.column_config.NumberColumn("Présence (TF-IDF)"),
                            "Poids du token": st.column_config.NumberColumn("Poids mathématique (Log-Odds)"),
                            "Impact Final": st.column_config.NumberColumn("Impact sur la décision")
                        },
                        hide_index=True,
                        use_container_width=True
                    )
                    st.caption(
                        "💡 **Comment lire ce tableau ?** L'**Impact Final** est la multiplication de la *Présence* par le *Poids*. "
                        "Un Impact positif pousse vers **Phishing**. Un Impact négatif pousse vers **Légitime**. "
                        "Les règles (Origine: heuristics) ont toujours une présence de 1.0 car ce sont des interrupteurs (Vrai/Faux)."
                    )
                else:
                    st.info("Aucun token ou règle active n'a été trouvé dans ce texte.")


# --- ONGLETS 2 & 3 : GÉNÉRATION ---
_LANGUAGE_MAP = {
    "français": "French",
    "english": "English",
    "español": "Spanish"
}

def _generation_ui(key_prefix: str, profile_label: str):
    st.markdown(f"### Générer un e-mail pour un {profile_label}")
    
    col1, col2 = st.columns(2)
    with col1:
        lang_choice = st.selectbox("Langue de l'e-mail", list(_LANGUAGE_MAP.keys()), key=f"{key_prefix}_lang")
        name = st.text_input("Nom", key=f"{key_prefix}_name")
        age = st.number_input("Âge", min_value=0, key=f"{key_prefix}_age")
    with col2:
        theme = st.selectbox("Thème", generate.EMAIL_THEMES, key=f"{key_prefix}_theme")
        location = st.text_input("Localisation", key=f"{key_prefix}_loc")
        
    description = st.text_area("Description (contexte, métier, entreprise...)", key=f"{key_prefix}_desc")

    if st.button(f"Générer l'e-mail ({profile_label})", type="primary", key=f"{key_prefix}_btn"):
        gguf_path = getattr(config, "GGUF_MODEL_PATH", "./phi2-phishing-Q4.gguf")
        if not Path(gguf_path).exists():
            st.error(
                f"Modèle GGUF introuvable à l'emplacement : `{gguf_path}`. "
                "Veuillez vérifier que le fichier est bien présent."
            )
            return

        profile = (
            f"name: {name or profile_label}; age: {age}; "
            f"location: {location}; description: {description}"
        )
        
        language_for_prompt = _LANGUAGE_MAP[lang_choice]

        with st.spinner("Génération en cours sur CPU (patientez 20 à 40 secondes)…"):
            email = generate.generate_with_finetuned_phi2(
                profile, 
                theme=theme, 
                language=language_for_prompt
            )
            
        if email:
            st.success("✅ E-mail généré avec succès !")
            st.text_area("Contenu de l'e-mail généré", value=email, height=300)
        else:
            st.error("Erreur lors de la génération. Vérifiez les logs de votre console.")

with tab_gen_individual:
    _generation_ui("ind", "individu")

with tab_gen_group:
    _generation_ui("grp", "groupe")