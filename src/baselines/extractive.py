"""Extractive baselines S0 (Lead-3) and S1 (TextRank) — tasks 2.4, 2.5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
PRED_DIR = REPO_ROOT / "predictions"


def split_sentences(text: str) -> list[str]:
    """Vietnamese sentence segmentation, with a whitespace fallback."""
    from underthesea import sent_tokenize

    try:
        sents = [s.strip() for s in sent_tokenize(text) if s.strip()]
    except Exception:
        sents = []
    if not sents:
        sents = [s.strip() for s in text.split("\n") if s.strip()] or [text.strip()]
    return sents


def lead_n(sentences: list[str], n: int) -> list[int]:
    return list(range(min(n, len(sentences))))


def textrank_scores(
    sentences: list[str],
    damping: float = 0.85,
    max_iter: int = 100,
    tolerance: float = 1e-6,
    word_segment: bool = True,
) -> np.ndarray:
    """TF-IDF cosine similarity graph + PageRank centrality, one score per sentence."""
    n = len(sentences)
    if n <= 1:
        return np.ones(n)

    from sklearn.feature_extraction.text import TfidfVectorizer

    texts = sentences
    if word_segment:
        from underthesea import word_tokenize

        try:
            texts = [word_tokenize(s, format="text") for s in sentences]
        except Exception:
            texts = sentences

    tfidf = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b").fit_transform(texts)

    sim = (tfidf @ tfidf.T).toarray()
    np.fill_diagonal(sim, 0.0)

    row_sums = sim.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition = sim / row_sums

    scores = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        prev = scores
        scores = (1.0 - damping) / n + damping * (transition.T @ scores)
        if np.abs(scores - prev).sum() < tolerance:
            break
    return scores


def textrank(
    sentences: list[str],
    n: int,
    damping: float = 0.85,
    max_iter: int = 100,
    tolerance: float = 1e-6,
    word_segment: bool = True,
) -> list[int]:
    """TF-IDF cosine similarity graph + PageRank. Returns selected indices."""
    if len(sentences) <= n:
        return list(range(len(sentences)))

    try:
        scores = textrank_scores(sentences, damping, max_iter, tolerance, word_segment)
    except ValueError:
        return lead_n(sentences, n)

    top = np.argsort(-scores)[:n]
    return sorted(int(i) for i in top)


def run(config_path: Path, limit: int | None, split_override: str | None,
        dataset_override: str | None = None) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    system_id = cfg["system_id"]
    method = cfg["model"]["method"]
    n_sents = cfg["model"]["num_sentences"]
    default_dataset = cfg["data"]["dataset"]
    default_split = cfg["data"].get("test_split", "test")
    dataset = dataset_override or default_dataset
    split = split_override or default_split

    src_path = DATA_DIR / dataset / f"{split}.jsonl"
    if not src_path.exists():
        raise SystemExit(f"missing {src_path} — run `python -m src.data.fetch --dataset {dataset}`")

    PRED_DIR.mkdir(exist_ok=True)
    parts = [system_id]
    if dataset != default_dataset:
        parts.append(dataset)
    if split != default_split:
        parts.append(split)
    out_path = PRED_DIR / (".".join(parts) + ".jsonl")

    n_written = 0
    with src_path.open(encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            sents = split_sentences(row["source"])

            if method == "lead":
                idx = lead_n(sents, n_sents)
            elif method == "textrank":
                idx = textrank(
                    sents,
                    n_sents,
                    damping=cfg["model"].get("damping", 0.85),
                    max_iter=cfg["model"].get("max_iter", 100),
                    tolerance=cfg["model"].get("tolerance", 1e-6),
                    word_segment=cfg["model"].get("word_segment", True),
                )
            else:
                raise SystemExit(f"unknown extractive method: {method}")

            fout.write(
                json.dumps(
                    {
                        "id": row["id"],
                        "reference": row["reference"],
                        "generated": " ".join(sents[j] for j in idx),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            n_written += 1
            if n_written % 2000 == 0:
                print(f"  ... {n_written}", flush=True)

    print(f"[{system_id}] wrote {n_written} predictions -> {out_path}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="cap rows (dev iteration)")
    ap.add_argument("--split", default=None, help="override the split in the config")
    ap.add_argument("--dataset", default=None,
                    help="override the dataset in the config, e.g. vietnews_vit5 to score "
                         "against the ViT5 repo's own test file")
    args = ap.parse_args()
    run(args.config, args.limit, args.split, args.dataset)
    return 0


if __name__ == "__main__":
    sys.exit(main())
