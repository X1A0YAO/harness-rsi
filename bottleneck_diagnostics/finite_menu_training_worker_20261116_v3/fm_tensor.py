"""Deterministic byte export for scalar and noncontiguous tensors; no eager Torch import."""


def update_tensor_hash(hasher, value, chunk_bytes=4*1024**2):
    import torch
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError('Positive bounded byte chunk size')
    # Flatten before changing element size: dtype-view rejects rank-zero floats.
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8)
    for start in range(0, raw.numel(), chunk_bytes):
        hasher.update(raw[start:start+chunk_bytes].cpu().numpy().tobytes())
