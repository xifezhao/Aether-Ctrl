"""32-State Lagrangian Chain-DP, Layered Stitching, and Greedy Hull Allocator.

Implements Section 5.3 (Proposition 1, Eqs. 19–22) of AETHER-Ctrl:
  - Exact reduction of each layer's 3^5 = 243 configurations to 2^5 = 32 binary 2-bit
    interface states z_l^(2) = I[beta_l = 2] in {0, 1}^5 (Eq. 20).
  - Exact forward dynamic programming over 32 states in O(L * (243 + 32^2)) scalar ops (Eq. 21).
  - Bisection over dual multiplier theta >= 0 followed by L+1 layered-stitching candidates
    beta^(m) = (beta^+_{1:m}, beta^-_{m+1:L}) and weak-duality a posteriori gap certificate
    Delta_gap (Eq. 22).
  - Additive special-case lower-convex-hull greedy solver (Proposition 1, Part 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class ChainDPResult:
    """Output of the 32-state Chain-DP + layered-stitching solver."""

    beta: np.ndarray              # Feasible primal allocation, shape (L, 5), values in {2, 3, 4}
    objective: float              # F_obj(beta^st)
    elastic_bytes: float          # sum_l Phi_{W,l}(beta_l^st)
    dual_lower_bound: float       # max_{theta in {theta^-, theta^+}} (L_dual(theta) - theta * B)
    delta_gap: float              # A posteriori suboptimality gap certificate >= 0 (Eq. 22)
    rel_gap: float                # delta_gap / max(objective, 1e-9)
    stitch_layer: int             # Optimal split m in {0, ..., L}
    theta_lo: float
    theta_hi: float


class ChainDPSolver:
    """Exact 32-state Lagrangian Chain-DP + layered-stitching allocator (Proposition 1)."""

    def __init__(
        self,
        num_layers: int,
        layer_module_bytes: np.ndarray,
        delta_e_gen: np.ndarray,
        delta_e_agt: np.ndarray,
        omega_intra: np.ndarray,
        omega_inter: np.ndarray,
    ) -> None:
        """Initialize solver with offline calibration tables.

        Args:
            num_layers: Number of Transformer layers L.
            layer_module_bytes: Per-module bytes for b in {2, 3, 4}, shape (5, 3).
            delta_e_gen: Single-module KL on general set, shape (L, 5, 3) for b in {2, 3, 4}.
            delta_e_agt: Single-module KL on agentic set, shape (L, 5, 3) for b in {2, 3, 4}.
            omega_intra: Intra-layer pairwise 2-bit excess, shape (L, 5, 5), symmetric, diag=0.
            omega_inter: Inter-layer pairwise 2-bit excess between layer l-1 and l,
                         shape (L-1, 5, 5) for l = 1..L-1 (0-indexed).
        """
        self.L = int(num_layers)
        self.layer_module_bytes = np.asarray(layer_module_bytes, dtype=np.float64)
        self.delta_e_gen = np.asarray(delta_e_gen, dtype=np.float64)
        self.delta_e_agt = np.asarray(delta_e_agt, dtype=np.float64)
        self.omega_intra = np.asarray(omega_intra, dtype=np.float64)
        self.omega_inter = np.asarray(omega_inter, dtype=np.float64)

        assert self.layer_module_bytes.shape == (5, 3)
        assert self.delta_e_gen.shape == (self.L, 5, 3)
        assert self.delta_e_agt.shape == (self.L, 5, 3)
        assert self.omega_intra.shape == (self.L, 5, 5)
        assert self.omega_inter.shape == (max(0, self.L - 1), 5, 5)

        # Precompute all 3^5 = 243 bit-width combinations in {2, 3, 4}^5
        grid = np.indices((3, 3, 3, 3, 3)).reshape(5, -1).T  # (243, 5) in {0, 1, 2}
        self.all_idx = grid  # 0->2bit, 1->3bit, 2->4bit
        self.all_bits = grid + 2  # (243, 5) in {2, 3, 4}

        # Map each of 243 configs to its 5-bit binary 2-bit mask z in {0..31}
        is_2bit = (self.all_bits == 2).astype(np.int64)  # (243, 5)
        bit_weights = np.array([1, 2, 4, 8, 16], dtype=np.int64)
        self.config_to_state = is_2bit @ bit_weights  # (243,) in 0..31

        # Group config indices by binary state z in 0..31
        self.state_configs = [
            np.where(self.config_to_state == s)[0] for s in range(32)
        ]

        # Precompute binary state matrix Z_bits of shape (32, 5)
        self.state_bits = np.array(
            [[(s >> j) & 1 for j in range(5)] for s in range(32)], dtype=np.float64
        )

        # Precompute per-config elastic bytes Phi_{W,l}(beta_l): shape (243,)
        cols = np.arange(5)[None, :]
        self.config_bytes = np.sum(self.layer_module_bytes[cols, self.all_idx], axis=1)

        # Precompute intra-layer quadratic cost for each (l, state z): shape (L, 32)
        # sum_{i < j} omega_intra[l, i, j] * z_i * z_j
        tri_u = np.triu(np.ones((5, 5), dtype=np.float64), k=1)
        self.intra_state_cost = np.zeros((self.L, 32), dtype=np.float64)
        for l in range(self.L):
            w_u = self.omega_intra[l] * tri_u
            # (32, 5) @ (5, 5) * (32, 5) -> sum over axis 1
            self.intra_state_cost[l] = np.sum((self.state_bits @ w_u) * self.state_bits, axis=1)

        # Precompute inter-layer transition matrix Psi_{l-1, l}(z_{l-1}, z_l): shape (L-1, 32, 32)
        self.psi_inter = np.zeros((max(0, self.L - 1), 32, 32), dtype=np.float64)
        for l in range(self.L - 1):
            self.psi_inter[l] = (self.state_bits @ self.omega_inter[l]) @ self.state_bits.T

        self.min_elastic_bytes = float(self.L * self.config_bytes[0])    # all 2-bit
        self.max_elastic_bytes = float(self.L * self.config_bytes[-1])   # all 4-bit

    def _layer_base_costs(
        self,
        d_t: float,
        beta_prev: Optional[np.ndarray],
        lambda_sw: float,
    ) -> np.ndarray:
        """Compute base cost (tilde_C_l + lambda_sw * ||beta_l - beta_prev_l||_1) for all (L, 243)."""
        c_mod = (1.0 - d_t) * self.delta_e_gen + d_t * self.delta_e_agt  # (L, 5, 3)
        costs = np.zeros((self.L, 243), dtype=np.float64)
        cols = np.arange(5)[None, :]
        for l in range(self.L):
            # Single-module KL sum over 5 modules for all 243 configs
            single = np.sum(c_mod[l, cols, self.all_idx], axis=1)
            intra = self.intra_state_cost[l, self.config_to_state]
            if beta_prev is not None and lambda_sw > 0.0:
                sw = lambda_sw * np.sum(np.abs(self.all_bits - beta_prev[l][None, :]), axis=1)
            else:
                sw = 0.0
            costs[l] = single + intra + sw
        return costs

    def evaluate_objective(
        self,
        beta: np.ndarray,
        d_t: float,
        beta_prev: Optional[np.ndarray] = None,
        lambda_sw: float = 0.0,
    ) -> Tuple[float, float]:
        """Exact evaluation of F_obj(beta) and elastic bytes sum_l Phi_{W,l}(beta_l)."""
        b_arr = np.asarray(beta, dtype=np.int64)
        idx = b_arr - 2
        c_mod = (1.0 - d_t) * self.delta_e_gen + d_t * self.delta_e_agt
        bit_weights = np.array([1, 2, 4, 8, 16], dtype=np.int64)
        states = ((b_arr == 2).astype(np.int64)) @ bit_weights  # (L,)

        total_obj = 0.0
        total_bytes = 0.0
        for l in range(self.L):
            for j in range(5):
                total_obj += float(c_mod[l, j, idx[l, j]])
                total_bytes += float(self.layer_module_bytes[j, idx[l, j]])
            total_obj += float(self.intra_state_cost[l, states[l]])
            if beta_prev is not None and lambda_sw > 0.0:
                total_obj += float(lambda_sw * np.sum(np.abs(b_arr[l] - beta_prev[l])))
            if l > 0:
                total_obj += float(self.psi_inter[l - 1, states[l - 1], states[l]])
        return total_obj, total_bytes

    def solve_lagrangian(
        self,
        theta: float,
        layer_base_costs: np.ndarray,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Solve min_beta F_obj(beta) + theta * sum_l Phi_{W,l}(beta_l) exactly via 32-state DP.

        Returns:
            (beta_opt (L, 5), dual_value L_dual(theta), f_obj(beta_opt), bytes(beta_opt))
        """
        phi = np.full((self.L, 32), np.inf, dtype=np.float64)
        best_cfg = np.zeros((self.L, 32), dtype=np.int64)

        # Eq. (20): Reduce 243 configs per layer to 32 binary interface states
        byte_penalty = theta * self.config_bytes  # (243,)
        for l in range(self.L):
            total_l = layer_base_costs[l] + byte_penalty
            for s in range(32):
                cfgs = self.state_configs[s]
                sub = total_l[cfgs]
                k = int(np.argmin(sub))
                phi[l, s] = sub[k]
                best_cfg[l, s] = cfgs[k]

        # Eq. (21): Forward dynamic programming over 32 states
        V = np.zeros((self.L, 32), dtype=np.float64)
        backptr = np.zeros((self.L, 32), dtype=np.int64)
        V[0] = phi[0]
        for l in range(1, self.L):
            # V[l-1, :, None] + psi_inter[l-1, :, :] -> shape (32, 32)
            cand = V[l - 1][:, None] + self.psi_inter[l - 1]
            prev_s = np.argmin(cand, axis=0)
            V[l] = phi[l] + cand[prev_s, np.arange(32)]
            backptr[l] = prev_s

        # Backtrack optimal trajectory
        states = np.zeros(self.L, dtype=np.int64)
        states[self.L - 1] = int(np.argmin(V[self.L - 1]))
        dual_val = float(V[self.L - 1, states[self.L - 1]])
        for l in range(self.L - 1, 0, -1):
            states[l - 1] = backptr[l, states[l]]

        beta = np.zeros((self.L, 5), dtype=np.int64)
        total_bytes = 0.0
        for l in range(self.L):
            cfg = int(best_cfg[l, states[l]])
            beta[l] = self.all_bits[cfg]
            total_bytes += float(self.config_bytes[cfg])
        f_obj = dual_val - theta * total_bytes
        return beta, dual_val, f_obj, total_bytes

    def solve(
        self,
        phi_w_budget: float,
        d_t: float,
        beta_prev: Optional[np.ndarray] = None,
        lambda_sw: float = 0.0,
        bisection_steps: int = 10,
    ) -> ChainDPResult:
        """Full 32-state Lagrangian Chain-DP + bisection + L+1 layered stitching (Prop. 1)."""
        layer_base_costs = self._layer_base_costs(d_t, beta_prev, lambda_sw)

        # Boundary checks: unconstrained (theta = 0) or below all-2-bit floor
        beta_0, dual_0, obj_0, bytes_0 = self.solve_lagrangian(0.0, layer_base_costs)
        if bytes_0 <= phi_w_budget:
            return ChainDPResult(
                beta=beta_0,
                objective=obj_0,
                elastic_bytes=bytes_0,
                dual_lower_bound=obj_0,
                delta_gap=0.0,
                rel_gap=0.0,
                stitch_layer=0,
                theta_lo=0.0,
                theta_hi=0.0,
            )

        if phi_w_budget <= self.min_elastic_bytes + 1e-6:
            beta_min = np.full((self.L, 5), 2, dtype=np.int64)
            obj_min, bytes_min = self.evaluate_objective(beta_min, d_t, beta_prev, lambda_sw)
            return ChainDPResult(
                beta=beta_min,
                objective=obj_min,
                elastic_bytes=bytes_min,
                dual_lower_bound=obj_min,
                delta_gap=0.0,
                rel_gap=0.0,
                stitch_layer=self.L,
                theta_lo=0.0,
                theta_hi=0.0,
            )

        # Bracket theta_lo (infeasible, bytes > B) and theta_hi (feasible, bytes <= B)
        theta_lo = 0.0
        beta_lo, dual_lo, _, bytes_lo = beta_0, dual_0, obj_0, bytes_0

        # Scale initial upper multiplier to KL / Byte magnitude
        max_kl_per_byte = float(
            np.max(layer_base_costs) / max(1.0, self.config_bytes[-1] - self.config_bytes[0])
        )
        theta_hi = max(1e-12, max_kl_per_byte * 2.0)
        beta_hi, dual_hi, _, bytes_hi = self.solve_lagrangian(theta_hi, layer_base_costs)
        expand = 0
        while bytes_hi > phi_w_budget and expand < 30:
            theta_lo = theta_hi
            beta_lo, dual_lo, bytes_lo = beta_hi, dual_hi, bytes_hi
            theta_hi *= 4.0
            beta_hi, dual_hi, _, bytes_hi = self.solve_lagrangian(theta_hi, layer_base_costs)
            expand += 1

        # Bisection over theta in [theta_lo, theta_hi]
        for _ in range(int(bisection_steps)):
            theta_mid = 0.5 * (theta_lo + theta_hi)
            b_mid, d_mid, _, by_mid = self.solve_lagrangian(theta_mid, layer_base_costs)
            if by_mid <= phi_w_budget:
                theta_hi = theta_mid
                beta_hi, dual_hi, bytes_hi = b_mid, d_mid, by_mid
            else:
                theta_lo = theta_mid
                beta_lo, dual_lo, bytes_lo = b_mid, d_mid, by_mid

        # L+1 layered-stitching candidates: beta^(m) = (beta_hi[0:m], beta_lo[m:L])
        best_beta = beta_hi.copy()
        best_obj, best_bytes = self.evaluate_objective(best_beta, d_t, beta_prev, lambda_sw)
        best_m = self.L

        for m in range(self.L + 1):
            cand = np.vstack([beta_hi[:m], beta_lo[m:]]) if 0 < m < self.L else (
                beta_lo.copy() if m == 0 else beta_hi.copy()
            )
            c_obj, c_bytes = self.evaluate_objective(cand, d_t, beta_prev, lambda_sw)
            if c_bytes <= phi_w_budget + 1e-6 and c_obj < best_obj:
                best_beta = cand
                best_obj = c_obj
                best_bytes = c_bytes
                best_m = m

        # Weak-duality lower bound (Eq. 22)
        lb_lo = dual_lo - theta_lo * phi_w_budget
        lb_hi = dual_hi - theta_hi * phi_w_budget
        dual_lb = max(lb_lo, lb_hi)
        delta_gap = max(0.0, best_obj - dual_lb)
        rel_gap = delta_gap / max(best_obj, 1e-9)

        return ChainDPResult(
            beta=best_beta,
            objective=best_obj,
            elastic_bytes=best_bytes,
            dual_lower_bound=dual_lb,
            delta_gap=delta_gap,
            rel_gap=rel_gap,
            stitch_layer=best_m,
            theta_lo=theta_lo,
            theta_hi=theta_hi,
        )


class GreedyHullSolver:
    """Additive special-case lower-convex-hull greedy solver (Proposition 1, Part 3).

    Used both as the Omega_uv = 0 ablation baseline and for fast verification.
    """

    def __init__(
        self,
        num_layers: int,
        layer_module_bytes: np.ndarray,
        delta_e_gen: np.ndarray,
        delta_e_agt: np.ndarray,
    ) -> None:
        self.L = int(num_layers)
        self.layer_module_bytes = np.asarray(layer_module_bytes, dtype=np.float64)
        self.delta_e_gen = np.asarray(delta_e_gen, dtype=np.float64)
        self.delta_e_agt = np.asarray(delta_e_agt, dtype=np.float64)

    def solve(self, phi_w_budget: float, d_t: float) -> Tuple[np.ndarray, float]:
        """Downgrade modules from 4-bit in ascending lower-convex-hull slope order."""
        c_mod = (1.0 - d_t) * self.delta_e_gen + d_t * self.delta_e_agt  # (L, 5, 3)
        beta = np.full((self.L, 5), 4, dtype=np.int64)
        cur_bytes = float(self.L * np.sum(self.layer_module_bytes[:, 2]))

        if cur_bytes <= phi_w_budget:
            return beta, cur_bytes

        # Build lower-convex-hull steps Q_hull (Proposition 1, Part 3)
        steps = []  # (slope, l, j, from_b, to_b, delta_bytes)
        for l in range(self.L):
            for j in range(5):
                db_43 = float(self.layer_module_bytes[j, 2] - self.layer_module_bytes[j, 1])
                db_32 = float(self.layer_module_bytes[j, 1] - self.layer_module_bytes[j, 0])
                dc_43 = float(c_mod[l, j, 1] - c_mod[l, j, 2])
                dc_32 = float(c_mod[l, j, 0] - c_mod[l, j, 1])
                rho_43 = dc_43 / max(db_43, 1e-12)
                rho_32 = dc_32 / max(db_32, 1e-12)
                if rho_43 >= rho_32:
                    # Merge non-convex 4->3->2 into atomic 4->2 hull step
                    rho_42 = (dc_43 + dc_32) / max(db_43 + db_32, 1e-12)
                    steps.append((rho_42, l, j, 4, 2, db_43 + db_32))
                else:
                    steps.append((rho_43, l, j, 4, 3, db_43))
                    steps.append((rho_32, l, j, 3, 2, db_32))

        steps.sort(key=lambda x: x[0])
        for _, l, j, from_b, to_b, db in steps:
            if cur_bytes <= phi_w_budget:
                break
            if beta[l, j] == from_b:
                beta[l, j] = to_b
                cur_bytes -= db
        return beta, cur_bytes
