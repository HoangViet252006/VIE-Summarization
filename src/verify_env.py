"""Environment acceptance test."""

from __future__ import annotations

import importlib
import sys

REQUIRED = [
    "torch",
    "transformers",
    "datasets",
    "accelerate",
    "sentencepiece",
    "rouge_score",
    "underthesea",
    "datasketch",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "yaml",
    "matplotlib",
    "tqdm",
]


def main() -> int:
    failures: list[str] = []

    print("=== imports ===")
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            print(f"  OK   {name:14} {getattr(mod, '__version__', 'n/a')}")
        except Exception as exc:
            print(f"  FAIL {name:14} {type(exc).__name__}: {exc}")
            failures.append(name)

    print("\n=== compute device ===")
    try:
        import torch

        if torch.cuda.is_available():
            device = f"cuda ({torch.cuda.get_device_name(0)})"
        elif torch.backends.mps.is_available():
            device = "mps (Apple Silicon)"
        else:
            device = "cpu"
        print(f"  device: {device}")
        if device == "cpu":
            print("  WARN: no GPU. Fine for baselines/eval; real fine-tuning needs Colab/Kaggle.")
    except Exception as exc:
        print(f"  FAIL torch device probe: {exc}")
        failures.append("torch-device")

    print("\n=== Vietnamese segmentation ===")
    try:
        from underthesea import sent_tokenize, word_tokenize

        text = "Thủ tướng Chính phủ đã ký quyết định mới. Quyết định có hiệu lực từ ngày 1/8."
        words = word_tokenize(text, format="text")
        sents = sent_tokenize(text)
        print(f"  word_tokenize: {words[:60]}...")
        print(f"  sent_tokenize: {len(sents)} sentences")
        if "_" not in words:
            print("  FAIL: no multi-syllable words joined — segmentation is not working")
            failures.append("underthesea-segmentation")
        if len(sents) != 2:
            print(f"  WARN: expected 2 sentences, got {len(sents)}")
    except Exception as exc:
        print(f"  FAIL underthesea: {type(exc).__name__}: {exc}")
        failures.append("underthesea")

    print("\n=== diacritic preservation in ROUGE tokenizers ===")
    try:
        from src.eval.metrics import SyllableTokenizer

        toks = SyllableTokenizer().tokenize("Thủ tướng Chính phủ")
        print(f"  tokens: {toks}")
        if any("ủ" in t or "ư" in t for t in toks):
            print("  OK   diacritics preserved")
        else:
            print("  FAIL diacritics stripped — ROUGE would be computed on mangled text")
            failures.append("diacritics")
    except Exception as exc:
        print(f"  FAIL metrics import: {type(exc).__name__}: {exc}")
        failures.append("metrics")

    print()
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
