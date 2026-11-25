"""KV-cache bytes per token from the model config (for converting engine token counts to GiB)."""

from __future__ import annotations

from functools import lru_cache

_DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "fp8": 1, "auto": 2}


@lru_cache(maxsize=None)
def kv_bytes_per_token(model: str, dtype: str = "bfloat16") -> int:
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model)
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    kv_heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
    return c.num_hidden_layers * kv_heads * head_dim * 2 * _DTYPE_BYTES[dtype]
