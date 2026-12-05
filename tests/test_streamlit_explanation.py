from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from streamlit.testing.v1 import AppTest

from phishing import config
from phishing.features import MetaFeaturesExtractor


def test_detection_displays_structural_explanation_for_pipeline(monkeypatch, tmp_path):
    examples = [
        "Urgent account security request. Verify your account now.",
        "Immediate payment account alert. Confirm access.",
        "Meeting notes for project planning.",
        "The team lunch is scheduled for Friday.",
    ]
    labels = [1, 1, 0, 0]
    pipeline = Pipeline([
        ("features", FeatureUnion([
            ("word_tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("char_tfidf", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 3), min_df=1,
            )),
            ("heuristics", MetaFeaturesExtractor()),
        ])),
        ("clf", MultinomialNB()),
    ])
    pipeline.fit(examples, labels)

    model_path = tmp_path / "naive_bayes.joblib"
    model_path.touch()
    monkeypatch.setattr(config, "NB_MODEL_PATH", model_path)
    monkeypatch.setattr(joblib, "load", lambda _: pipeline)

    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(str(app_path)).run()
    app.text_area[0].set_value(examples[0])
    app.button[0].click().run()

    assert not app.exception
    assert any(
        "Résumé partiel" in element.value for element in app.subheader
    )
    assert any(
        "Détail complet par familles de signaux" in element.value
        for element in app.subheader
    )
    rendered_explanation = "\n".join(element.value for element in app.markdown)
    assert "Motifs de mots" in rendered_explanation
    assert "Motifs de caractères" in rendered_explanation
    assert "Pression ou urgence" in rendered_explanation
