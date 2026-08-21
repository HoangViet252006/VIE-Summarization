"""The single place where a raw source string becomes the exact string fed to the model."""

from __future__ import annotations

EOS = "</s>"

_SALIENCE_MODES = {"lead_textrank", "textrank"}


def _salience_select(
    source: str, mode: str, tokenizer, max_source_length: int, lead_sentences: int
) -> str:
    """Budget-aware sentence selection for X1. Returns a string, sentences in ORIGINAL order."""
    from src.baselines.extractive import split_sentences, textrank_scores

    sents = split_sentences(source)
    n = len(sents)
    if n <= 1:
        return source

    lead_idx = set(range(min(lead_sentences, n))) if mode == "lead_textrank" else set()
    remaining = [i for i in range(n) if i not in lead_idx]

    sent_len = [len(tokenizer(s, add_special_tokens=False)["input_ids"]) for s in sents]
    selected = set(lead_idx)
    total = sum(sent_len[i] for i in selected)

    if remaining:
        try:
            scores = textrank_scores([sents[i] for i in remaining])
        except ValueError:
            ranked = list(remaining)
        else:
            ranked = [remaining[j] for j in (-scores).argsort()]
        for i in ranked:
            if total + sent_len[i] <= max_source_length:
                selected.add(i)
                total += sent_len[i]

    return " ".join(sents[i] for i in sorted(selected))


def construct_body(
    source: str,
    mode: str,
    *,
    tokenizer=None,
    max_source_length: int | None = None,
    lead_sentences: int = 3,
) -> str:
    """Apply the input-construction strategy. `head_truncation` defers to the tokenizer."""
    if mode == "head_truncation":
        return source
    if mode in _SALIENCE_MODES:
        if tokenizer is None or max_source_length is None:
            raise ValueError(
                f"input_construction={mode!r} needs a tokenizer and max_source_length "
                "(pass them through format_source) for budget-aware sentence selection."
            )
        return _salience_select(source, mode, tokenizer, int(max_source_length), int(lead_sentences))
    raise ValueError(f"unknown input_construction: {mode}")


def format_source(
    source: str,
    *,
    mode: str = "head_truncation",
    task_prefix: str = "",
    append_eos: bool = False,
    tokenizer=None,
    max_source_length: int | None = None,
    lead_sentences: int = 3,
) -> str:
    """Build the exact string handed to the tokenizer, at train time and at inference time."""
    body = construct_body(
        source, mode, tokenizer=tokenizer, max_source_length=max_source_length,
        lead_sentences=lead_sentences,
    )
    return f"{task_prefix}{body}{EOS if append_eos else ''}"


def preprocessing_from_config(cfg: dict) -> dict:
    """Read the `preprocessing:` block, defaulting to ViT5's own (no prefix, EOS appended)."""
    pcfg = cfg.get("preprocessing") or {}
    return {
        "task_prefix": pcfg.get("task_prefix", ""),
        "append_eos": bool(pcfg.get("append_eos", True)),
    }
