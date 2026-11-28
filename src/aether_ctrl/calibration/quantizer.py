"""Slab-separated nested 2/3/4-bit group quantizer (Section 3.2 & Section 6.1).

Simulates exact nested bit-plane truncation:
  - A 4-bit asymmetric group-quantized integer q4 in {0..15} decomposes into
    Base Slab (top 2 MSBs: q2 = q4 >> 2),
    Refine Slab 3 (bit 1: q3 = q4 >> 1),
    Refine Slab 4 (bit 0: q4).
  - Executing at b in {2, 3, 4} uses strictly the first b bit-planes without reloading.
"""

from __future__ import annotations

from typing import Union

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def nested_bit_slice_quantize(
    weight: Union["torch.Tensor", np.ndarray],
    bit_width: int,
    group_size: int = 128,
):
    """Apply nested 2/3/4-bit asymmetric group quantization matching bit-sliced slabs."""
    if bit_width not in (2, 3, 4):
        raise ValueError(f"bit_width must be in {{2, 3, 4}}, got {bit_width}")

    if HAS_TORCH and isinstance(weight, torch.Tensor):
        orig_shape = weight.shape
        orig_dtype = weight.dtype
        w = weight.detach().float().reshape(-1)
        pad = (group_size - (w.numel() % group_size)) % group_size
        if pad > 0:
            w = torch.nn.functional.pad(w, (0, pad))
        w_g = w.view(-1, group_size)
        w_min = w_g.min(dim=1, keepdim=True).values
        w_max = w_g.max(dim=1, keepdim=True).values
        scale4 = torch.clamp((w_max - w_min) / 15.0, min=1e-8)
        q4 = torch.round((w_g - w_min) / scale4).clamp(0, 15).to(torch.int32)

        shift = 4 - bit_width
        q_trunc = (q4 >> shift) << shift
        # Midpoint reconstruction offset for truncated LSBs
        lsb_offset = (1 << (shift - 1)) if shift > 0 else 0
        w_hat = w_min + (q_trunc.float() + lsb_offset) * scale4
        w_hat = w_hat.reshape(-1)
        if pad > 0:
            w_hat = w_hat[:-pad]
        return w_hat.view(orig_shape).to(orig_dtype)

    # Pure NumPy fallback
    w_np = np.asarray(weight, dtype=np.float32)
    orig_shape = w_np.shape
    flat = w_np.reshape(-1)
    pad = (group_size - (flat.size % group_size)) % group_size
    if pad > 0:
        flat = np.pad(flat, (0, pad))
    w_g = flat.reshape(-1, group_size)
    w_min = w_g.min(axis=1, keepdims=True)
    w_max = w_g.max(axis=1, keepdims=True)
    scale4 = np.maximum((w_max - w_min) / 15.0, 1e-8)
    q4 = np.clip(np.round((w_g - w_min) / scale4), 0, 15).astype(np.int32)

    shift = 4 - bit_width
    q_trunc = (q4 >> shift) << shift
    lsb_offset = (1 << (shift - 1)) if shift > 0 else 0
    w_hat = w_min + (q_trunc.astype(np.float32) + lsb_offset) * scale4
    w_hat = w_hat.reshape(-1)
    if pad > 0:
        w_hat = w_hat[:-pad]
    return w_hat.reshape(orig_shape)
