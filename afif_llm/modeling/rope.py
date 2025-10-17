import torch


def generate_rotary_embeddings(head_dim: int, seq_len: int, base: float = 10000.0):
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2).float()[: head_dim // 2] / head_dim))
    positions = torch.arange(seq_len, device=freqs.device, dtype=torch.float32)
    angles = torch.outer(positions, freqs)
    return torch.polar(torch.ones_like(angles), angles)


def _prepare_for_broadcast(rotary_emb: torch.Tensor, tensor: torch.Tensor):
    ndim = tensor.ndim
    assert 0 <= 1 < ndim
    assert rotary_emb.shape == (tensor.shape[1], tensor.shape[-1])
    shape = [dim if i == 1 or i == ndim - 1 else 1 for i, dim in enumerate(tensor.shape)]
    return rotary_emb.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = _prepare_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)
