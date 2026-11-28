"""Optional cold-state full 4-bit batch self-speculative decoding gate.

Implements Section 5.4 (Eq. 23) of AETHER-Ctrl:
  Speedup(alpha_acc, n_draft, c_draft, c_verify) =
      (1 - alpha_acc^(n_draft+1)) / ((1 - alpha_acc) * (c_verify + n_draft * c_draft))
"""

from __future__ import annotations

import numpy as np


class SelfSpeculationGate:
    """Online acceptance-rate gate for cold-state (NONE) self-speculation."""

    def __init__(
        self,
        n_draft: int = 3,
        c_draft: float = 0.60,
        c_verify: float = 1.08,
        speedup_threshold: float = 1.10,
        ema_alpha: float = 0.15,
    ) -> None:
        self.n_draft = int(n_draft)
        self.c_draft = float(c_draft)
        self.c_verify = float(c_verify)
        self.speedup_threshold = float(speedup_threshold)
        self.ema_alpha = float(ema_alpha)
        self.alpha_hat: float = 0.80

    @staticmethod
    def expected_speedup(
        alpha_acc: float,
        n_draft: int = 3,
        c_draft: float = 0.60,
        c_verify: float = 1.08,
    ) -> float:
        """Closed-form expected speedup (Eq. 23)."""
        a = float(np.clip(alpha_acc, 0.0, 0.999999))
        if abs(1.0 - a) < 1e-9:
            expected_tokens = float(n_draft + 1)
        else:
            expected_tokens = (1.0 - a ** (n_draft + 1)) / (1.0 - a)
        denom = c_verify + n_draft * c_draft
        return expected_tokens / denom

    def break_even_alpha(self, target_speedup: float = 1.0) -> float:
        """Numerical break-even acceptance rate alpha_acc for given target speedup."""
        lo, hi = 0.0, 0.9999
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.expected_speedup(mid, self.n_draft, self.c_draft, self.c_verify) < target_speedup:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def update(self, observed_accept_rate: float) -> float:
        """Update sliding EMA acceptance rate."""
        obs = float(np.clip(observed_accept_rate, 0.0, 1.0))
        self.alpha_hat = (1.0 - self.ema_alpha) * self.alpha_hat + self.ema_alpha * obs
        return self.alpha_hat

    def should_enable(self, thermal_state: str) -> bool:
        """Enable strictly when thermal_state == 'NONE' and Speedup(alpha_hat) > 1.10."""
        if thermal_state != "NONE":
            return False
        return (
            self.expected_speedup(self.alpha_hat, self.n_draft, self.c_draft, self.c_verify)
            > self.speedup_threshold
        )
