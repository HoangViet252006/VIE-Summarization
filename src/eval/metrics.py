"""ROUGE at three tokenizations + auxiliary metrics."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

from rouge_score import rouge_scorer

ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")

ROUGE_TYPES_ALL = ROUGE_TYPES + ("rougeLsum",)
ROUGE_TYPES_QUALITY = ROUGE_TYPES_ALL

_PUNCT = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS = re.compile(r"\s+", flags=re.UNICODE)


def nfc(text: str) -> str:
    """Compose to NFC before anything tokenizes the string."""
    return unicodedata.normalize("NFC", text)


def _clean(text: str) -> str:
    return _WS.sub(" ", _PUNCT.sub(" ", nfc(text).lower())).strip()


_UNDERSCORE_WORD = re.compile(r"\w+_\w+", flags=re.UNICODE)


def is_pre_segmented(text: str) -> bool:
    return bool(_UNDERSCORE_WORD.search(text))


class SyllableTokenizer:
    """TRUE syllable tokenizer, diacritic-preserving."""

    def tokenize(self, text: str) -> list[str]:
        cleaned = _clean(text.replace("_", " "))
        return cleaned.split() if cleaned else []


class WordSegmentedTokenizer:
    """Word-level tokenizer: multi-syllable words count as one token."""

    def __init__(self) -> None:
        from underthesea import word_tokenize

        self._segment = word_tokenize

    def tokenize(self, text: str) -> list[str]:
        if not text.strip():
            return []
        text = _WS.sub(" ", text)
        if is_pre_segmented(text):
            segmented = text
        else:
            try:
                segmented = self._segment(text, format="text")
            except Exception:
                segmented = text
        cleaned = _clean(segmented)
        return cleaned.split() if cleaned else []


class PaperTokenizer:
    """`rouge_score`'s own default tokenizer — reproduced on purpose, not by accident."""

    def tokenize(self, text: str) -> list[str]:
        from rouge_score.tokenize import tokenize as rouge_default_tokenize

        return rouge_default_tokenize(nfc(text), None)


_TOKENIZERS = {
    "syllable": SyllableTokenizer,
    "word": WordSegmentedTokenizer,
    "paper": PaperTokenizer,
}

_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[^\Wa-z\d_])", flags=re.UNICODE)


def split_sentences(text: str) -> list[str]:
    """Vietnamese sentence split, used to build ROUGE-Lsum's newline-delimited input."""
    if not text or not text.strip():
        return []
    text = nfc(text)
    try:
        from underthesea import sent_tokenize

        sents = [s.strip() for s in sent_tokenize(text) if s.strip()]
        if sents:
            return sents
    except Exception:
        pass
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def rougelsum_text(text: str) -> str:
    """Newline-delimit sentences so `rouge_score` can compute a real ROUGE-Lsum."""
    return "\n".join(split_sentences(text))

QUALITY_TOKENIZATIONS = ("syllable", "word")


@dataclass(frozen=True)
class RougeResult:
    """Per-example scores plus their means. Per-example values feed the paired bootstrap."""

    tokenization: str
    per_example: dict[str, list[float]]

    @property
    def means(self) -> dict[str, float]:
        return {
            k: (100.0 * sum(v) / len(v) if v else 0.0) for k, v in self.per_example.items()
        }

    @property
    def mid(self) -> dict[str, float]:
        """Bootstrap `.mid` F-measure — the aggregation ViT5's own eval code reports."""
        return {k: 100.0 * mid_fmeasure(v) for k, v in self.per_example.items()}

    def __repr__(self) -> str:
        m = self.means
        return (
            f"<RougeResult {self.tokenization} "
            + " ".join(f"{k}={m[k]:.2f}" for k in ROUGE_TYPES)
            + f" n={len(next(iter(self.per_example.values()), []))}>"
        )


_MID_SAMPLES = 500
_MID_SEED = 42


def mid_fmeasure(per_example: Sequence[float], n_samples: int = _MID_SAMPLES,
                 seed: int = _MID_SEED) -> float:
    """Median of `n_samples` bootstrap resample means, as a fraction in [0, 1]."""
    import numpy as np

    scores = np.asarray(per_example, dtype=float)
    if scores.size == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, scores.size, size=(n_samples, scores.size))
    return float(np.median(scores[idx].mean(axis=1)))


def compute_rouge(
    predictions: Sequence[str],
    references: Sequence[str],
    tokenization: str = "syllable",
) -> RougeResult:
    """ROUGE-1/2/L F1, plus ROUGE-Lsum on the quality tokenizations."""
    if len(predictions) != len(references):
        raise ValueError(f"length mismatch: {len(predictions)} preds vs {len(references)} refs")
    if tokenization not in _TOKENIZERS:
        raise ValueError(f"tokenization must be one of {sorted(_TOKENIZERS)}")

    types = ROUGE_TYPES_ALL
    scorer = rouge_scorer.RougeScorer(
        list(types), use_stemmer=False, tokenizer=_TOKENIZERS[tokenization]()
    )
    per_example: dict[str, list[float]] = {t: [] for t in types}
    needs_sentences = tokenization in QUALITY_TOKENIZATIONS
    for pred, ref in zip(predictions, references):
        p, r = (rougelsum_text(pred), rougelsum_text(ref)) if needs_sentences else (pred, ref)
        scores = scorer.score(r, p)
        for t in types:
            per_example[t].append(scores[t].fmeasure)
    return RougeResult(tokenization=tokenization, per_example=per_example)


def compute_all_tokenizations(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, RougeResult]:
    """All three tokenizations: the two quality metrics plus the paper-calibration one."""
    return {t: compute_rouge(predictions, references, t) for t in _TOKENIZERS}


def compute_both_tokenizations(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, RougeResult]:
    """The two quality tokenizations only. Kept for call sites that must not see `paper`."""
    return {t: compute_rouge(predictions, references, t) for t in QUALITY_TOKENIZATIONS}


def _ngrams(tokens: Sequence[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def novel_ngram_ratio(prediction: str, source: str, n: int = 2) -> float:
    """Fraction of prediction n-grams absent from the source."""
    tok = SyllableTokenizer()
    pred_ngrams = _ngrams(tok.tokenize(prediction), n)
    if not pred_ngrams:
        return 0.0
    src_ngrams = set(_ngrams(tok.tokenize(source), n))
    return sum(1 for g in pred_ngrams if g not in src_ngrams) / len(pred_ngrams)


def repeated_ngram_ratio(prediction: str, n: int = 3) -> float:
    """Fraction of n-grams that are duplicates within the prediction — the `RED` diagnostic."""
    tok = SyllableTokenizer()
    grams = _ngrams(tok.tokenize(prediction), n)
    if not grams:
        return 0.0
    return 1.0 - (len(set(grams)) / len(grams))


def length_stats(predictions: Iterable[str]) -> dict[str, float]:
    tok = SyllableTokenizer()
    lengths = [len(tok.tokenize(p)) for p in predictions]
    if not lengths:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(lengths)
    return {
        "mean": sum(lengths) / len(lengths),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
        "p50": float(ordered[len(ordered) // 2]),
    }
