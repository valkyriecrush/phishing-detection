import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from check_source_overlap import measure_overlap, normalize  # noqa: E402


def test_normalize_strips_punctuation_and_case():
    assert normalize("Hello,   World!!") == "hello world"


def test_measure_overlap_detects_known_duplicates():
    reference = pd.Series([
        "urgent please verify your account immediately at this link to avoid suspension",
        "quarterly report attached for your review before the meeting tomorrow",
    ])
    # 2 des 4 candidats sont des quasi-doublons du texte de référence (mêmes mots,
    # ponctuation/majuscules différentes), 2 sont complètement distincts
    candidates = pd.Series([
        "URGENT PLEASE VERIFY your account immediately at this link to avoid suspension!!",
        "completely unrelated text about the weather forecast for next week",
        "Quarterly report attached for your review before the meeting tomorrow.",
        "another unrelated sentence about a football match last weekend",
    ])
    result = measure_overlap(reference, candidates, sample_size=4, snippet_len=40)
    assert result["n_hits"] == 2
    assert result["overlap_rate"] == 0.5


def test_measure_overlap_returns_zero_for_disjoint_corpora():
    reference = pd.Series(["aaaa bbbb cccc dddd eeee ffff gggg hhhh"])
    candidates = pd.Series(["zzzz yyyy xxxx wwww vvvv uuuu tttt ssss"])
    result = measure_overlap(reference, candidates, sample_size=1, snippet_len=10)
    assert result["overlap_rate"] == 0.0
