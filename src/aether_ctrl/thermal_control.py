"""Outer thermal-power budget mapper, bounded-prior RLS, 2-state RC, and Theorem 1 guards.

Implements Section 4 (Eqs. 7–16) and Appendix B.2 (Eqs. 36–39) of AETHER-Ctrl:
  - Duty-cycle linear power model (Eqs. 7–9).
  - N_p-step closed-form multi-regime byte budget Phi_{budget,k} (Eqs. 10–12).
  - Unprivileged ADPF headroom proxy mapper (Section 4.3).
  - Excitation-gated directional-forgetting RLS projected onto Theta_th (Eq. 13).
  - Two-state Cauer junction–skin RC state-space model (Eqs. 14, 36–39).
  - Theorem 1 worst-case thermal stability guards over Theta_th (Eqs. 15–16).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

try:
    from scipy.linalg import expm as _expm
except ImportError:
    def _expm(mat: np.ndarray) -> np.ndarray:
        """Exact closed-form 2x2 matrix exponential fallback via eigendecomposition (pure NumPy)."""
        vals, vecs = np.linalg.eig(mat)
        return np.real(vecs @ np.diag(np.exp(vals)) @ np.linalg.inv(vecs))


@dataclass(frozen=True)
class ThermalPriorBox:
    """Compact physical thermal prior set Theta_th = [a_min, a_max] x [R_min, R_max]."""

    a_min: float = 0.950
    a_max: float = 0.995
    r_min: float = 5.0
    r_max: float = 14.0

    def project(self, a_hat: float, r_hat: float) -> Tuple[float, float]:
        """Euclidean projection onto Theta_th."""
        return (
            float(np.clip(a_hat, self.a_min, self.a_max)),
            float(np.clip(r_hat, self.r_min, self.r_max)),
        )


def duty_cycle_power_model(
    phi_tot_bytes: float,
    bw_eff_bytes_s: float,
    tps_tgt: float,
    p_idle_w: float,
    p_act_w: float,
    e_mem_j_per_byte: float,
    e_cmp_j_per_tok: float,
    pacing_enabled: bool = True,
) -> Tuple[float, float, float]:
    """Compute (achieved TPS, active duty cycle zeta_k, average package power P_k) (Eqs. 7–9)."""
    bw_tps = bw_eff_bytes_s / max(phi_tot_bytes, 1.0)
    tps = min(tps_tgt, bw_tps) if pacing_enabled else bw_tps
    zeta = float(np.clip((tps * phi_tot_bytes) / max(bw_eff_bytes_s, 1.0), 0.0, 1.0))
    e_mem_eff = e_mem_j_per_byte + p_act_w / max(bw_eff_bytes_s, 1.0)
    power_w = p_idle_w + e_mem_eff * tps * phi_tot_bytes + e_cmp_j_per_tok * tps
    return float(tps), zeta, float(power_w)


class ThermalBudgetMapper:
    """Closed-form N_p-step multi-regime byte budget mapper (Eqs. 11–12)."""

    def __init__(
        self,
        t_max_c: float,
        t_ambient_c: float,
        horizon_steps: int,
        tps_tgt: float,
        p_idle_w: float,
        p_act_w: float,
        e_mem_j_per_byte: float,
        e_cmp_j_per_tok: float,
    ) -> None:
        self.t_max_c = float(t_max_c)
        self.t_ambient_c = float(t_ambient_c)
        self.horizon_steps = int(horizon_steps)
        self.tps_tgt = float(tps_tgt)
        self.p_idle_w = float(p_idle_w)
        self.p_act_w = float(p_act_w)
        self.e_mem_j_per_byte = float(e_mem_j_per_byte)
        self.e_cmp_j_per_tok = float(e_cmp_j_per_tok)

    def p_allow_np(self, t_k: float, a_th: float, r_th: float, horizon: int | None = None) -> float:
        """Closed-form N_p-step allowable power P_{allow,k}^{(N_p)} (Eq. 11)."""
        n_p = self.horizon_steps if horizon is None else int(horizon)
        a_np = float(a_th) ** n_p
        denom = float(r_th) * max(1.0 - a_np, 1e-9)
        num = self.t_max_c - a_np * t_k - (1.0 - a_np) * self.t_ambient_c
        return float(num / denom)

    def compute_budget_bytes(
        self,
        p_allow_w: float,
        bw_eff_bytes_s: float,
        phi_ram_bytes: float,
        tps_tgt_override: float | None = None,
    ) -> Tuple[float, str]:
        """Unified 3-regime per-token byte budget Phi_{budget,k} (Eq. 12).

        Returns:
            (phi_budget_bytes, binding_regime in {'bw', 'power', 'ram'})
        """
        tps = self.tps_tgt if tps_tgt_override is None else float(tps_tgt_override)
        bw_term = bw_eff_bytes_s / max(tps, 1e-6)
        e_mem_eff = self.e_mem_j_per_byte + self.p_act_w / max(bw_eff_bytes_s, 1.0)
        p_cmp = self.e_cmp_j_per_tok * tps
        power_term = (p_allow_w - self.p_idle_w - p_cmp) / max(e_mem_eff * tps, 1e-12)
        ram_term = float(phi_ram_bytes)

        terms = {"bw": bw_term, "power": power_term, "ram": ram_term}
        binding = min(terms, key=terms.get)  # type: ignore[arg-type]
        return float(terms[binding]), binding


class ADPFHeadroomMapper:
    """Unprivileged commercial path mapping Android ADPF headroom H_os in [0, 1] (Sec. 4.3)."""

    def __init__(self, gamma_curve: float = 1.15, quant_levels: int = 20) -> None:
        self.gamma_curve = float(gamma_curve)
        self.quant_levels = int(quant_levels)

    def thermal_byte_ceiling(
        self,
        h_os: float,
        phi_min_bytes: float,
        phi_max_bytes: float,
    ) -> float:
        """Monotonic map H_os in [0, 1] -> Phi_th(H_os) in [Phi_min, Phi_max]."""
        h_clamped = float(np.clip(h_os, 0.0, 1.0))
        # Quantize to simulate coarse OS headroom reporting
        h_q = round(h_clamped * self.quant_levels) / self.quant_levels
        frac = max(0.0, 1.0 - (h_q ** self.gamma_curve))
        return float(phi_min_bytes + frac * (phi_max_bytes - phi_min_bytes))


class BoundedPriorRLS:
    """Excitation-gated directional-forgetting RLS projected onto Theta_th (Sec. 4.3, Eq. 13).

    Identifies [a_th, b_th] in:
        (T_{k+1} - T_a) = a_th * (T_k - T_a) + b_th * P_k
    and recovers R_th = b_th / (1 - a_th), projected onto Theta_th.
    """

    def __init__(
        self,
        prior_box: ThermalPriorBox,
        t_ambient_c: float,
        a_init: float = 0.985,
        r_init: float = 10.0,
        p_exc_w: float = 0.30,
        forgetting_gamma: float = 0.98,
        cov_reset_trace_max: float = 25.0,
        enable_guards: bool = True,
    ) -> None:
        self.prior_box = prior_box
        self.t_ambient_c = float(t_ambient_c)
        self.a_hat = float(a_init)
        self.r_hat = float(r_init)
        self.b_hat = self.r_hat * (1.0 - self.a_hat)
        self.p_exc_w = float(p_exc_w)
        self.gamma = float(forgetting_gamma)
        self.cov_reset_trace_max = float(cov_reset_trace_max)
        self.enable_guards = bool(enable_guards)

        self.theta_vec = np.array([self.a_hat, self.b_hat], dtype=np.float64)
        self.P_cov = np.diag([1e-3, 1e-2]).astype(np.float64)
        self.p_ema: float | None = None
        self.updates_applied: int = 0

    def update(self, t_prev: float, p_prev: float, t_curr: float) -> Tuple[float, float, bool]:
        """Process one (T_k, P_k, T_{k+1}) transition. Returns (a_hat, r_hat, updated)."""
        if self.p_ema is None:
            self.p_ema = float(p_prev)
        else:
            self.p_ema = 0.92 * self.p_ema + 0.08 * float(p_prev)

        # Excitation gate: skip update during steady-state constant-power collinear segments
        if self.enable_guards and abs(float(p_prev) - self.p_ema) < self.p_exc_w:
            return self.a_hat, self.r_hat, False

        phi = np.array([float(t_prev) - self.t_ambient_c, float(p_prev)], dtype=np.float64)
        y = float(t_curr) - self.t_ambient_c
        err = y - float(phi @ self.theta_vec)

        if self.enable_guards:
            # Directional forgetting + covariance trace cap (prevents windup)
            p_phi = self.P_cov @ phi
            denom = self.gamma + float(phi @ p_phi)
            k_gain = p_phi / max(denom, 1e-9)
            self.theta_vec = self.theta_vec + k_gain * err
            # Directional covariance update along excited direction phi
            self.P_cov = self.P_cov - np.outer(k_gain, p_phi)
            phi_norm2 = float(phi @ phi)
            if phi_norm2 > 1e-9:
                proj = np.outer(phi, phi) / phi_norm2
                self.P_cov = self.P_cov + ((1.0 / self.gamma) - 1.0) * (proj @ self.P_cov @ proj)
            if float(np.trace(self.P_cov)) > self.cov_reset_trace_max:
                self.P_cov = np.diag([1e-3, 1e-2]).astype(np.float64)

            a_raw = float(self.theta_vec[0])
            b_raw = float(self.theta_vec[1])
            r_raw = b_raw / max(1.0 - a_raw, 1e-4)
            self.a_hat, self.r_hat = self.prior_box.project(a_raw, r_raw)
            self.b_hat = self.r_hat * (1.0 - self.a_hat)
            self.theta_vec = np.array([self.a_hat, self.b_hat], dtype=np.float64)
        else:
            # Unconstrained exponential-forgetting RLS (for Fig. 9 windup diagnostic)
            p_phi = self.P_cov @ phi
            denom = self.gamma + float(phi @ p_phi)
            k_gain = p_phi / max(denom, 1e-12)
            self.theta_vec = self.theta_vec + k_gain * err
            self.P_cov = (self.P_cov - np.outer(k_gain, p_phi)) / self.gamma
            self.a_hat = float(self.theta_vec[0])
            self.b_hat = float(self.theta_vec[1])
            self.r_hat = float(self.b_hat / max(abs(1.0 - self.a_hat), 5e-3))

        self.updates_applied += 1
        return self.a_hat, self.r_hat, True


class TwoStateRCModel:
    """Two-state Cauer junction–skin RC state-space model (Eqs. 14, 36–39)."""

    def __init__(
        self,
        r_js: float,
        r_sa: float,
        c_j: float,
        c_s: float,
        dt_s: float,
        t_ambient_c: float,
        t_junc_max_c: float,
        t_skin_max_c: float,
    ) -> None:
        self.r_js = float(r_js)
        self.r_sa = float(r_sa)
        self.c_j = float(c_j)
        self.c_s = float(c_s)
        self.dt_s = float(dt_s)
        self.t_ambient_c = float(t_ambient_c)
        self.t_junc_max_c = float(t_junc_max_c)
        self.t_skin_max_c = float(t_skin_max_c)

        # Continuous-time Metzler state-space matrices (Eq. 36)
        self.A_c = np.array(
            [
                [-1.0 / (self.r_js * self.c_j), 1.0 / (self.r_js * self.c_j)],
                [
                    1.0 / (self.r_js * self.c_s),
                    -(1.0 / self.c_s) * (1.0 / self.r_js + 1.0 / self.r_sa),
                ],
            ],
            dtype=np.float64,
        )
        self.b_c = np.array([1.0 / self.c_j, 0.0], dtype=np.float64)
        self.d_c = np.array([0.0, 1.0 / (self.r_sa * self.c_s)], dtype=np.float64)

        # Exact zero-order-hold discretization (Eq. 37)
        self.A_th = _expm(self.A_c * self.dt_s)
        A_c_inv = np.linalg.inv(self.A_c)
        self.b_th = A_c_inv @ (self.A_th - np.eye(2)) @ self.b_c
        self.d_th = (np.eye(2) - self.A_th) @ np.ones(2, dtype=np.float64)

    def step(self, t_vec: np.ndarray, power_w: float) -> np.ndarray:
        """Advance [T_junc, T_skin] by one control period dt_s (Eq. 37)."""
        return self.A_th @ t_vec + self.b_th * float(power_w) + self.d_th * self.t_ambient_c

    def forecast_np(self, t_vec: np.ndarray, power_w: float, n_steps: int) -> np.ndarray:
        """Exact N_p-step forecast under constant power P (Eq. 38)."""
        A_np = np.linalg.matrix_power(self.A_th, int(n_steps))
        g_np = np.linalg.solve(np.eye(2) - self.A_th, (np.eye(2) - A_np) @ self.b_th)
        return (
            A_np @ t_vec
            + (np.eye(2) - A_np) @ np.ones(2, dtype=np.float64) * self.t_ambient_c
            + g_np * float(power_w)
        )

    def p_allow_np(self, t_vec: np.ndarray, n_steps: int) -> float:
        """Dual-constraint scalar allowable power P_{allow,k}^{(N_p, 2st)} (Eq. 39)."""
        A_np = np.linalg.matrix_power(self.A_th, int(n_steps))
        g_np = np.linalg.solve(np.eye(2) - self.A_th, (np.eye(2) - A_np) @ self.b_th)
        free_resp = A_np @ t_vec + (np.eye(2) - A_np) @ np.ones(2, dtype=np.float64) * self.t_ambient_c
        t_max = np.array([self.t_junc_max_c, self.t_skin_max_c], dtype=np.float64)
        p_bounds = (t_max - free_resp) / np.maximum(g_np, 1e-9)
        return float(np.min(p_bounds))


class ThermalStabilityGuard:
    """Theorem 1 worst-case thermal upgrade/downgrade guards over Theta_th (Eqs. 14–16)."""

    def __init__(
        self,
        prior_box: ThermalPriorBox,
        t_ambient_c: float,
        t_hi_c: float,
        horizon_steps: int,
        m_hys: int,
        delta_p_max_w: float = 0.40,
        delta_p_d_w: float = 0.20,
        guard_mode: str = "dwell",  # "none" | "dwell" | "steady"
    ) -> None:
        self.prior_box = prior_box
        self.t_ambient_c = float(t_ambient_c)
        self.t_hi_c = float(t_hi_c)
        self.horizon_steps = int(horizon_steps)
        self.m_hys = int(m_hys)
        self.delta_p_max_w = float(delta_p_max_w)
        self.delta_p_d_w = float(delta_p_d_w)
        self.guard_mode = guard_mode
        self.steps_since_transition: int = m_hys  # allow initial commit

    def reset(self) -> None:
        self.steps_since_transition = self.m_hys

    def t_inf_wc(self, p_w: float) -> float:
        """Worst-case steady-state temperature T_inf^wc(P) = T_a + R_max * P."""
        return self.t_ambient_c + self.prior_box.r_max * float(p_w)

    def worst_case_forecast(self, t_k: float, p_w: float, n_steps: int) -> float:
        """Exact two-endpoint worst-case n-step forecast over Theta_th (Eq. 14)."""
        t_inf = self.t_inf_wc(p_w)
        vals = []
        for a in (self.prior_box.a_min, self.prior_box.a_max):
            a_n = a ** int(n_steps)
            vals.append((1.0 - a_n) * t_inf + a_n * float(t_k))
        return float(max(vals))

    def should_downgrade(self, t_k: float, p_cur_w: float) -> bool:
        """Rule (b): Immediate downgrade whenever T_hat_{k+N_p}^wc(T_k, P_cur) > T_hi."""
        if self.guard_mode == "none":
            return float(t_k) > self.t_hi_c
        return self.worst_case_forecast(t_k, p_cur_w, self.horizon_steps) > self.t_hi_c

    def can_upgrade(self, t_k: float, p_up_w: float) -> bool:
        """Rule (c): Dwell interval + Eq. (15) two-endpoint guard (+ optional Eq. (16) steady guard)."""
        if self.guard_mode == "none":
            return float(t_k) < self.t_hi_c - 0.1

        if self.steps_since_transition < self.m_hys:
            return False

        p_bar = float(p_up_w) + self.delta_p_d_w + self.delta_p_max_w
        end_0 = self.worst_case_forecast(t_k, p_bar, self.horizon_steps)
        end_m = self.worst_case_forecast(t_k, p_bar, self.horizon_steps + self.m_hys)
        if max(end_0, end_m) >= self.t_hi_c:
            return False

        if self.guard_mode == "steady":
            if self.t_inf_wc(p_bar) >= self.t_hi_c:
                return False

        return True

    def can_upgrade_2d(
        self,
        t_vec: np.ndarray,
        p_up_w: float,
        two_state_model: TwoStateRCModel,
    ) -> bool:
        """2D dwell guard checking all discrete steps m in {0..m_hys} (Appendix B.2)."""
        if self.steps_since_transition < self.m_hys:
            return False
        p_bar = float(p_up_w) + self.delta_p_d_w + self.delta_p_max_w
        t_cur = np.asarray(t_vec, dtype=np.float64).copy()
        for _ in range(self.m_hys + 1):
            t_fut = two_state_model.forecast_np(t_cur, p_bar, self.horizon_steps)
            if t_fut[0] >= two_state_model.t_junc_max_c or t_fut[1] >= two_state_model.t_skin_max_c:
                return False
            t_cur = two_state_model.step(t_cur, p_bar)
        return True

    def record_step(self, transitioned: bool) -> None:
        if transitioned:
            self.steps_since_transition = 0
        else:
            self.steps_since_transition += 1
