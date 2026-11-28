"""Physics-grounded 2-state Cauer RC thermal plant and ODPM rail power simulator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from ..thermal_control import TwoStateRCModel
from .device_profiles import DeviceProfile


@dataclass
class PlantStepResult:
    t_junc_c: float
    t_skin_c: float
    rail_power_w: float
    tps_achieved: float
    duty_cycle_zeta: float


class AndroidThermalPlant:
    """Two-state junction–skin Cauer RC thermal plant with realistic SoC power physics."""

    def __init__(
        self,
        device: DeviceProfile,
        dt_s: float = 2.0,
        seed: int = 42,
        disturbance_std_w: float = 0.08,
    ) -> None:
        self.device = device
        self.dt_s = float(dt_s)
        self.rng = np.random.default_rng(seed)
        self.disturbance_std_w = float(disturbance_std_w)
        self.rc = TwoStateRCModel(
            r_js=device.r_js_k_per_w,
            r_sa=device.r_sa_k_per_w,
            c_j=device.c_j_j_per_k,
            c_s=device.c_s_j_per_k,
            dt_s=dt_s,
            t_ambient_c=device.ambient_temp_c,
            t_junc_max_c=device.t_junc_max_c,
            t_skin_max_c=device.t_skin_max_c,
        )
        self.t_vec = np.array(
            [device.initial_junc_temp_c, device.initial_skin_temp_c], dtype=np.float64
        )

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t_vec = np.array(
            [self.device.initial_junc_temp_c, self.device.initial_skin_temp_c], dtype=np.float64
        )

    @property
    def t_junc_c(self) -> float:
        return float(self.t_vec[0])

    @property
    def t_skin_c(self) -> float:
        return float(self.t_vec[1])

    def compute_power_and_tps(
        self,
        phi_tot_bytes: float,
        bw_eff_bytes_s: float,
        tps_tgt: float,
        pacing_enabled: bool,
        avg_bpw: float,
        thread_scale: float = 1.0,
        reload_stall_s: float = 0.0,
    ) -> Tuple[float, float, float]:
        """Compute instantaneous TPS, active bus duty cycle zeta, and ODPM rail power (W).

        Includes:
          - Memory-bound power paradox when pacing_enabled=False (zeta=1.0).
          - Slight bit-unpacking compute overhead at 2-bit (+6% per-token compute).
          - Mild sub-linear wake-up overhead when zeta < 0.40 (matches Sec. 7.2 Assumption A2).
        """
        eff_bw = bw_eff_bytes_s * float(np.clip(thread_scale, 0.4, 1.0))
        raw_tps = eff_bw / max(phi_tot_bytes, 1.0)
        if reload_stall_s > 0.0:
            active_frac = max(0.05, (self.dt_s - reload_stall_s) / self.dt_s)
            raw_tps *= active_frac

        tps = min(tps_tgt, raw_tps) if pacing_enabled else raw_tps
        zeta = float(np.clip((tps * phi_tot_bytes) / max(eff_bw, 1.0), 0.0, 1.0))

        # Slight bit-unpacking overhead at lower bit-widths
        unpack_factor = 1.0 + 0.03 * max(0.0, 4.0 - avg_bpw)
        e_cmp_tok = self.device.e_cmp_j_per_token_base * unpack_factor

        # Duty-cycle linear base + mild wake-up non-linearity at low duty cycle
        wakeup_w = self.device.wakeup_overhead_w * (1.0 - zeta) * (1.0 if pacing_enabled and zeta < 0.98 else 0.0)
        p_mem = self.device.e_mem_j_per_byte * tps * phi_tot_bytes
        p_cmp = e_cmp_tok * tps
        p_static = self.device.p_idle_w + zeta * self.device.p_act_w

        # Bounded stochastic disturbance |Delta P_j| <= 0.35 W
        noise_w = float(np.clip(self.rng.normal(0.0, self.disturbance_std_w), -0.35, 0.35))
        total_power_w = max(self.device.p_idle_w, p_static + p_mem + p_cmp + wakeup_w + noise_w)
        return float(tps), zeta, float(total_power_w)

    def step(
        self,
        phi_tot_bytes: float,
        bw_eff_bytes_s: float,
        tps_tgt: float,
        pacing_enabled: bool,
        avg_bpw: float,
        thread_scale: float = 1.0,
        reload_stall_s: float = 0.0,
    ) -> PlantStepResult:
        """Advance physical plant by one control interval dt_s."""
        tps, zeta, power_w = self.compute_power_and_tps(
            phi_tot_bytes=phi_tot_bytes,
            bw_eff_bytes_s=bw_eff_bytes_s,
            tps_tgt=tps_tgt,
            pacing_enabled=pacing_enabled,
            avg_bpw=avg_bpw,
            thread_scale=thread_scale,
            reload_stall_s=reload_stall_s,
        )
        self.t_vec = self.rc.step(self.t_vec, power_w)
        return PlantStepResult(
            t_junc_c=float(self.t_vec[0]),
            t_skin_c=float(self.t_vec[1]),
            rail_power_w=power_w,
            tps_achieved=tps,
            duty_cycle_zeta=zeta,
        )
