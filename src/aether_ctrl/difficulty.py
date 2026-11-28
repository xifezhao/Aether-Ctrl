"""De-oscillated task difficulty proxy D_t and unit-calibrated switching penalty lambda_sw.

Implements Section 5.2 (Eqs. 16, 17, and 18) of AETHER-Ctrl:
  - Top-64 renormalized entropy with low-pass EMA smoothing (Eq. 16).
  - Feedback-free grammar-anchored difficulty score quantized into K_D bins (Eq. 17).
  - Dimensionally consistent switching penalty lambda_sw = chi_sw * median(Delta E_u^mix(3)) (Eq. 18).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


class DifficultyProxy:
    """Zero-extra-forward de-oscillated task difficulty proxy D_t in [0, 1]."""

    def __init__(
        self,
        k_bins: int = 8,
        ema_alpha: float = 0.20,
        weights: Sequence[float] = (0.60, 0.25, 0.15),
    ) -> None:
        if len(weights) != 3:
            raise ValueError("weights must be a 3-tuple (omega_1, omega_2, omega_3)")
        self.k_bins = int(k_bins)
        self.ema_alpha = float(ema_alpha)
        self.omega_1, self.omega_2, self.omega_3 = (float(w) for w in weights)
        self.h_bar: float = 0.0

    def reset(self) -> None:
        self.h_bar = 0.0

    @staticmethod
    def top64_normalized_entropy(top64_probs: np.ndarray) -> float:
        """Compute Ent(p_tilde) / log(64) strictly over Top-64 probabilities."""
        p = np.asarray(top64_probs, dtype=np.float64)
        p = np.clip(p, 0.0, None)
        s = float(np.sum(p))
        if s <= 0.0:
            return 0.0
        p = p / s
        nz = p[p > 1e-12]
        ent = -float(np.sum(nz * np.log(nz)))
        return float(np.clip(ent / math.log(64.0), 0.0, 1.0))

    def update(
        self,
        in_json_tool_state: bool,
        in_math_code_vocab: bool,
        top64_probs: np.ndarray | None = None,
        normalized_entropy_override: float | None = None,
    ) -> tuple[float, int]:
        """Update EMA entropy and return (D_t in [0, 1], discrete bin in {1..K_D})."""
        if normalized_entropy_override is not None:
            h_norm = float(np.clip(normalized_entropy_override, 0.0, 1.0))
        elif top64_probs is not None:
            h_norm = self.top64_normalized_entropy(top64_probs)
        else:
            h_norm = 0.0

        self.h_bar = (1.0 - self.ema_alpha) * self.h_bar + self.ema_alpha * h_norm
        raw = (
            self.omega_1 * (1.0 if in_json_tool_state else 0.0)
            + self.omega_2 * self.h_bar
            + self.omega_3 * (1.0 if in_math_code_vocab else 0.0)
        )
        clipped = float(np.clip(raw, 0.0, 1.0))
        # Quantize into K_D discrete bins (1..K_D) and map back to [0, 1]
        bin_idx = min(self.k_bins, max(1, int(math.floor(clipped * self.k_bins)) + 1))
        if clipped >= 1.0:
            bin_idx = self.k_bins
        d_quant = (bin_idx - 1) / max(1, self.k_bins - 1)
        return float(d_quant), bin_idx


def compute_calibrated_lambda_sw(
    delta_e_gen_3bit: np.ndarray,
    delta_e_agt_3bit: np.ndarray,
    chi_sw: float = 0.30,
    memory_pressure_scale: float = 1.0,
) -> float:
    """Compute unit-calibrated lambda_sw in nats/bit (Eq. 18).

    lambda_sw = chi_sw * median_{u in U} Delta E_u^mix(3) * memory_pressure_scale.
    """
    mix_3bit = 0.5 * (np.asarray(delta_e_gen_3bit, dtype=np.float64) + np.asarray(delta_e_agt_3bit, dtype=np.float64))
    median_1bit_kl = float(np.median(mix_3bit))
    return float(max(0.0, chi_sw * median_1bit_kl * memory_pressure_scale))
