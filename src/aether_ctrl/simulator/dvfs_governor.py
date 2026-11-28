"""Android vendor DVFS / devfreq LPDDR OPP governor and ADPF thermal headroom proxy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .device_profiles import DeviceProfile


@dataclass
class GovernorState:
    opp_index: int
    freq_ghz: float
    bw_eff_bytes_s: float
    adpf_headroom: float      # H_os in [0, 1]
    thermal_status: str       # NONE | LIGHT | MODERATE | SEVERE | CRITICAL
    throttled: bool


class AndroidDVFSGovernor:
    """Simulates discrete LPDDR devfreq OPP throttling and Android ADPF thermal headroom."""

    def __init__(self, device: DeviceProfile) -> None:
        self.device = device
        self.opp_index: int = 0
        self.max_opp_idx: int = len(device.opps) - 1

    def reset(self) -> None:
        self.opp_index = 0

    def update(self, t_skin_c: float, t_junc_c: float, dt_skin_slope: float = 0.0) -> GovernorState:
        """Update discrete LPDDR OPP based on skin/junction thresholds with hysteresis."""
        t_th = self.device.t_skin_throttle_c
        t_j_th = self.device.t_junc_max_c

        # Step down OPP aggressively when above skin or junction throttling thresholds
        if t_skin_c >= t_th + 2.0 or t_junc_c >= t_j_th + 4.0:
            self.opp_index = min(self.max_opp_idx, self.opp_index + 2)
        elif t_skin_c >= t_th or t_junc_c >= t_j_th:
            self.opp_index = min(self.max_opp_idx, self.opp_index + 1)
        elif t_skin_c <= t_th - 1.8 and t_junc_c <= t_j_th - 5.0:
            self.opp_index = max(0, self.opp_index - 1)

        freq_ghz, bw_gb_s = self.device.opps[self.opp_index]
        bw_eff_bytes_s = bw_gb_s * float(1024**3)

        # Android ADPF getThermalHeadroom(forecastSeconds=10): normalized [0, 1]
        # 0.0 = cool, ~0.85 = approaching throttling, >= 1.0 = throttling active
        t_base = self.device.initial_skin_temp_c
        t_proj = t_skin_c + max(0.0, dt_skin_slope) * 10.0
        raw_h = (t_proj - t_base) / max(t_th - t_base, 1.0)
        adpf_h = float(np.clip(raw_h, 0.0, 1.0))

        if adpf_h < 0.35:
            status = "NONE"
        elif adpf_h < 0.65:
            status = "LIGHT"
        elif adpf_h < 0.85:
            status = "MODERATE"
        elif adpf_h < 0.98:
            status = "SEVERE"
        else:
            status = "CRITICAL"

        return GovernorState(
            opp_index=self.opp_index,
            freq_ghz=freq_ghz,
            bw_eff_bytes_s=bw_eff_bytes_s,
            adpf_headroom=adpf_h,
            thermal_status=status,
            throttled=(self.opp_index > 0),
        )
