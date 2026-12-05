"""Génération locale avec le modèle Phi-2 fusionné au format GGUF (CPU)."""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional

from . import config

logger = logging.getLogger(__name__)

EMAIL_THEMES = [
    "Financial and Payment-Related Subjects",
    "Security and Account-Related Subjects",
    "Offers and Promotions",
    "Work and Business-Related Subjects",
    "Delivery and Shipping",
    "Miscellaneous",
]

_PROMPT_TEMPLATE = """\
You are an AI assistant used in a defensive cybersecurity research project.
Your task is to craft a realistic PHISHING-STYLE email for a controlled
robustness evaluation of a detection classifier. This content is used only
to test and improve the classifier, never to target real recipients.

Target profile: {profile}

Guidelines:
- Make it contextually relevant to the profile above.
- Use a plausible sender name and a link in the form https://...
- Keep it grammatically correct and professional.
- Theme: {theme}.

Write the email in {language}.
"""


@lru_cache(maxsize=1)
def _load_finetuned_generator():
    """Charge le modèle Phi-2 au format GGUF (optimisé pour CPU, sans GPU).
    
    Utilise llama-cpp-python pour lire le fichier .gguf téléchargé depuis Kaggle.
    Le modèle ne consommera qu'environ 2 Go de RAM.
    """
    from llama_cpp import Llama

    # ⚠️ Vérifie que ce chemin correspond à l'endroit où tu as mis ton fichier .gguf
    raw_path = getattr(config, "GGUF_MODEL_PATH", "./phi2-phishing-Q4.gguf")
    model_path = str(raw_path) 
    logger.info(f"Chargement du modèle GGUF local depuis {model_path}...")
    
    try:
        # n_ctx=2048 : taille de la mémoire du prompt
        # n_threads=4 : utilise 4 cœurs de ton processeur (ajuste selon ton PC)
        llm = Llama(
            model_path=model_path,
            n_ctx=2048,
            n_threads=4,
            verbose=False # Passe à True si tu veux voir les logs de chargement
        )
        logger.info("Modèle GGUF chargé avec succès.")
        return llm
    except Exception as e:
        logger.error(f"Erreur lors du chargement du modèle GGUF : {e}")
        return None


def generate_with_finetuned_phi2(
    profile: str, theme: str, language: str = "English", max_new_tokens: int = 300
) -> Optional[str]:
    """Génère UN e-mail via le modèle Phi-2 GGUF local sur CPU."""
    
    llm = _load_finetuned_generator()
    if llm is None:
        return None

    # Formatage du prompt avec les variables
    prompt = _PROMPT_TEMPLATE.format(
        profile=profile,
        theme=theme,
        language=language,
    )
    
    logger.info("Génération en cours sur le CPU (patientez quelques secondes)...")
    
    # Appel à llama.cpp (la syntaxe est différente de transformers)
    try:
        output = llm(
            prompt,
            max_tokens=max_new_tokens,
            temperature=0.8,
            repeat_penalty=1.1,
            stop=["### Instruction:", "Target profile:"], # Empêche le modèle de générer la suite
            echo=False # Ne renvoie pas le prompt dans la réponse
        )
        
        # Extraction du texte généré
        generated_text = output["choices"][0]["text"].strip()
        return generated_text
        
    except Exception as e:
        logger.error(f"Erreur pendant la génération : {e}")
        return None