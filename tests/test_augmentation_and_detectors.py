import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing.ai_detector import ai_generated_likelihood, stylometric_features  # noqa: E402
from phishing.augmentation import (augment_corpus, inject_typos,  # noqa: E402
                                    synonym_substitution)


def test_inject_typos_changes_some_characters_deterministically():
    rng = random.Random(0)
    original = "verify your account immediately please"
    typoed = inject_typos(original, p=0.5, rng=rng)
    assert len(typoed) == len(original)
    assert typoed != original  # avec p=0.5 sur une phrase longue, très improbable qu'aucun caractère ne change


def test_inject_typos_with_zero_probability_is_noop():
    assert inject_typos("hello world", p=0.0) == "hello world"


def test_synonym_substitution_preserves_short_words():
    rng = random.Random(0)
    # les mots courts (<4 lettres) ne doivent jamais être substitués
    text = "a to of it is"
    out = synonym_substitution(text, p=1.0, rng=rng)
    assert out == text


def test_augment_corpus_multiplies_dataset_size():
    texts = ["hello team see you tomorrow", "urgent verify your account now"]
    labels = [0, 1]
    aug_texts, aug_labels = augment_corpus(texts, labels, factor=2, random_state=0)
    assert len(aug_texts) == len(texts) * 3  # original + 2 copies augmentées
    assert len(aug_labels) == len(aug_texts)
    # les labels des exemples augmentés doivent correspondre aux originaux
    assert aug_labels[: len(texts)] == labels


def test_stylometric_features_on_empty_text():
    feats = stylometric_features("")
    assert feats["avg_sentence_len_words"] == 0.0


def test_ai_generated_likelihood_bounded():
    score = ai_generated_likelihood(
        "Dear Sir, I hope this message finds you well. I am writing to inform you "
        "that your account requires verification. Please proceed promptly."
    )
    assert 0.0 <= score <= 1.0


def test_ai_generated_likelihood_neutral_on_empty_text():
    assert ai_generated_likelihood("") == 0.5
