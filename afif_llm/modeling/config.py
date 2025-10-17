from dataclasses import dataclass
from typing import Optional

@dataclass
class AfifLLMArgs:
    dim: int = 4096
    n_layers: int = 32
    n_heads: int = 32
    n_kv_heads: Optional[int] = None
    vocab_size: int = -1
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float] = None
    norm_eps: float = 2e-3
    rope_theta: float = 500000
    max_batch_size: int = 32
    max_seq_len: int = 2048
