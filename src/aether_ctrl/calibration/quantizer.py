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
    act_scales: Union["torch.Tensor", np.ndarray, None] = None,
):
    """Apply zero-bias activation-salient nested 2/3/4-bit group quantization.

    Physical layout contract (Section 3.2):
      - Within each group of `group_size` weights, the top-k salient weights (ranked by
        `|w| * act_scales` when calibration input channel RMS is provided, or `|w|`
        otherwise) are protected in metadata (absorbed in nu_meta), preventing
        heavy-tailed weight/activation outliers from collapsing the 2-bit dynamic range.
      - Remaining bulk weights are quantized to 4-bit integers q4 in {0..15} over a
        clipped range and truncated via exact MSB bit-slicing `q_trunc = (q4 >> shift) << shift`
        with exact unbiased midpoint offset `0.5 * ((1 << shift) - 1)` and exact group-mean
        preservation in the group zero-point.
    """
    if bit_width not in (2, 3, 4):
        raise ValueError(f"bit_width must be in {{2, 3, 4}}, got {bit_width}")

    shift = 4 - bit_width
    lsb_offset = 0.5 * float((1 << shift) - 1)

    if HAS_TORCH and isinstance(weight, torch.Tensor):
        orig_shape = weight.shape
        orig_dtype = weight.dtype
        wf = weight.detach().float()
        if act_scales is not None and isinstance(act_scales, torch.Tensor) and wf.ndim == 2:
            sal = (wf.abs() * act_scales.to(wf.device).float().unsqueeze(0)).reshape(-1)
        else:
            sal = wf.abs().reshape(-1)
        w = wf.reshape(-1)
        pad = (group_size - (w.numel() % group_size)) % group_size
        if pad > 0:
            w = torch.nn.functional.pad(w, (0, pad))
            sal = torch.nn.functional.pad(sal, (0, pad))
        w_g = w.view(-1, group_size)
        sal_g = sal.view(-1, group_size)

        # Protect top-2 salient weights per 128-weight group (~1.5% weights, absorbed in nu_meta)
        k_out = max(1, group_size // 64)
        _, top_idx = torch.topk(sal_g, k=k_out, dim=1)
        out_mask = torch.zeros_like(w_g, dtype=torch.bool)
        out_mask.scatter_(1, top_idx, True)

        grp_mean = w_g.mean(dim=1, keepdim=True)
        w_bulk = torch.where(out_mask, grp_mean, w_g)

        # Clipped range (0.92 shrink at sub-4-bit) for higher bulk SQNR
        w_min = w_bulk.min(dim=1, keepdim=True).values
        w_max = w_bulk.max(dim=1, keepdim=True).values
        center = 0.5 * (w_min + w_max)
        half_span = 0.46 * (w_max - w_min)
        c_min = center - half_span
        scale4 = torch.clamp((2.0 * half_span) / 15.0, min=1e-8)

        q4 = torch.round((w_bulk - c_min) / scale4).clamp(0, 15).to(torch.int32)
        q_trunc = (q4 >> shift) << shift
        w_hat = c_min + (q_trunc.float() + lsb_offset) * scale4
        w_hat = torch.where(out_mask, w_g, w_hat)
        # Absorb exact zero-mean residual into the group zero-point
        w_hat = w_hat + (grp_mean - w_hat.mean(dim=1, keepdim=True))

        w_hat = w_hat.reshape(-1)
        if pad > 0:
            w_hat = w_hat[:-pad]
        return w_hat.view(orig_shape).to(orig_dtype)

    # Pure NumPy fallback
    w_np = np.asarray(weight, dtype=np.float32)
    orig_shape = w_np.shape
    if act_scales is not None and w_np.ndim == 2:
        sal_flat = (np.abs(w_np) * np.asarray(act_scales, dtype=np.float32)[None, :]).reshape(-1)
    else:
        sal_flat = np.abs(w_np).reshape(-1)
    flat = w_np.reshape(-1)
    pad = (group_size - (flat.size % group_size)) % group_size
    if pad > 0:
        flat = np.pad(flat, (0, pad))
        sal_flat = np.pad(sal_flat, (0, pad))
    w_g = flat.reshape(-1, group_size)
    sal_g = sal_flat.reshape(-1, group_size)

    k_out = max(1, group_size // 64)
    top_idx = np.argpartition(sal_g, -k_out, axis=1)[:, -k_out:]
    out_mask = np.zeros_like(w_g, dtype=bool)
    np.put_along_axis(out_mask, top_idx, True, axis=1)

    grp_mean = w_g.mean(axis=1, keepdims=True)
    w_bulk = np.where(out_mask, grp_mean, w_g)
    w_min = w_bulk.min(axis=1, keepdims=True)
    w_max = w_bulk.max(axis=1, keepdims=True)
    center = 0.5 * (w_min + w_max)
    half_span = 0.46 * (w_max - w_min)
    c_min = center - half_span
    scale4 = np.maximum((2.0 * half_span) / 15.0, 1e-8)

    q4 = np.clip(np.round((w_bulk - c_min) / scale4), 0, 15).astype(np.int32)
    q_trunc = (q4 >> shift) << shift
    w_hat = c_min + (q_trunc.astype(np.float32) + lsb_offset) * scale4
    w_hat = np.where(out_mask, w_g, w_hat)
    w_hat = w_hat + (grp_mean - w_hat.mean(axis=1, keepdims=True))

    w_hat = w_hat.reshape(-1)
    if pad > 0:
        w_hat = w_hat[:-pad]
    return w_hat.reshape(orig_shape)
