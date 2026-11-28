"""Foreground Android UI rendering Jank (%) model under LPDDR bus contention.

Models Section 7.4 (Fig. 7c):
  - When local LLM decoding saturates the memory bus (zeta_k ~ 1.0) without non-spinning
    inter-token sleep, foreground 60/120 Hz scrolling threads experience frame-deadline misses.
  - Lower active duty cycle (zeta_k < 1) via clock_nanosleep + worker parking proportionally
    reduces memory-bus and CPU scheduling contention.
"""

from __future__ import annotations

import numpy as np

from .device_profiles import DeviceProfile


class ForegroundJankModel:
    """Simulates foreground app scrolling dropped frames (%) via dumpsys gfxinfo."""

    def __init__(self, device: DeviceProfile, seed: int = 42) -> None:
        self.device = device
        self.rng = np.random.default_rng(seed)

    def estimate_jank_pct(
        self,
        duty_cycle_zeta: float,
        pacing_enabled: bool,
        avg_bpw: float,
    ) -> float:
        """Estimate foreground dropped-frame percentage during concurrent scrolling."""
        z = float(np.clip(duty_cycle_zeta, 0.0, 1.0))
        # 120 Hz has tighter 8.33 ms frame budget than 60 Hz (16.67 ms)
        hz_factor = 1.12 if self.device.ui_refresh_hz >= 120 else 0.88
        # Uncapped 2-bit runs higher token rate -> more frequent CPU/thread-pool wakeups
        rate_contention = 1.14 if (not pacing_enabled and avg_bpw < 2.5) else 1.0
        # Non-linear bus queueing contention grows sharply as zeta -> 1.0
        base_jank = 1.8 + 15.8 * (z**2.35) * hz_factor * rate_contention
        if not pacing_enabled:
            base_jank += 1.6  # Busy-wait thread pool scheduling interference
        noise = float(self.rng.normal(0.0, 0.45))
        return float(np.clip(base_jank + noise, 0.5, 45.0))
