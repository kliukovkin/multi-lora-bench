"""Pre-tokenized prompts of an exact input length (docs/DESIGN.md, "Prompts and output length")."""

from __future__ import annotations

import numpy as np

from .seeds import stream


def ordinary_token_ids(tokenizer) -> np.ndarray:
    """Token IDs of the base vocabulary, excluding special and added tokens."""
    special = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    ids = np.arange(tokenizer.vocab_size)
    return ids[~np.isin(ids, list(special))]


def make_prompts(n: int, input_len: int, vocab: np.ndarray, seed: int) -> np.ndarray:
    """n distinct prompts of exactly input_len token IDs, drawn uniformly from `vocab`."""
    rng = stream(seed, "prompts")
    p = vocab[rng.integers(0, len(vocab), size=(n, input_len))]
    if n > 1 and len({row.tobytes() for row in p}) != n:
        raise RuntimeError("duplicate prompts drawn; increase input_len")
    return p
