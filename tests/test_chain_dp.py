"""Unit & exactness tests for 32-state Lagrangian Chain-DP & layered stitching (Proposition 1)."""

import itertools
import numpy as np

from aether_ctrl.accounting import TrafficAccountant
from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.chain_dp import ChainDPSolver, GreedyHullSolver
from aether_ctrl.simulator import load_model_specs


def test_32state_lagrangian_exact_vs_bruteforce_small_L():
    """Verify 32-state Chain-DP finds the exact global Lagrangian minimizer against brute force for L=2."""
    L = 2
    tables = build_calibrated_tables(L, seed=123)
    mod_bytes = np.array(
        [
            [2.0, 3.0, 4.0],
            [2.0, 3.0, 4.0],
            [4.0, 6.0, 8.0],
            [4.0, 6.0, 8.0],
            [4.0, 6.0, 8.0],
        ],
        dtype=np.float64,
    )
    solver = ChainDPSolver(
        num_layers=L,
        layer_module_bytes=mod_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
        omega_intra=tables.omega_intra,
        omega_inter=tables.omega_inter,
    )

    beta_prev = np.full((L, 5), 4, dtype=np.int64)
    d_t = 0.65
    lambda_sw = 0.01
    theta = 0.025
    base_costs = solver._layer_base_costs(d_t, beta_prev, lambda_sw)
    beta_dp, dual_dp, f_dp, bytes_dp = solver.solve_lagrangian(theta, base_costs)

    # Brute-force over all 243 x 243 = 59,049 combinations
    best_lag = np.inf
    for c0 in range(243):
        s0 = solver.config_to_state[c0]
        cost0 = base_costs[0, c0] + theta * solver.config_bytes[c0]
        for c1 in range(243):
            s1 = solver.config_to_state[c1]
            lag = cost0 + base_costs[1, c1] + theta * solver.config_bytes[c1] + solver.psi_inter[0, s0, s1]
            if lag < best_lag:
                best_lag = lag

    assert np.isclose(dual_dp, best_lag, rtol=1e-9, atol=1e-9)
    f_eval, b_eval = solver.evaluate_objective(beta_dp, d_t, beta_prev, lambda_sw)
    assert np.isclose(f_dp, f_eval, atol=1e-9)
    assert np.isclose(bytes_dp, b_eval, atol=1e-9)


def test_layered_stitching_feasibility_and_nonnegative_gap():
    """Verify Proposition 1: stitched primal is strictly feasible and Delta_gap >= 0."""
    models = load_model_specs()
    m3b = models["llama_3_2_3b"]
    acct = TrafficAccountant(m3b)
    tables = build_calibrated_tables(m3b.num_layers, seed=42)
    solver = ChainDPSolver(
        num_layers=m3b.num_layers,
        layer_module_bytes=acct.layer_module_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
        omega_intra=tables.omega_intra,
        omega_inter=tables.omega_inter,
    )
    beta_prev = np.full((m3b.num_layers, 5), 4, dtype=np.int64)
    for frac in (0.15, 0.35, 0.55, 0.75):
        bud = solver.min_elastic_bytes + frac * (solver.max_elastic_bytes - solver.min_elastic_bytes)
        res = solver.solve(bud, d_t=0.70, beta_prev=beta_prev, lambda_sw=0.005, bisection_steps=10)
        assert res.elastic_bytes <= bud + 1e-6
        assert res.delta_gap >= -1e-9
        assert res.rel_gap < 0.10


def test_greedy_hull_feasibility():
    models = load_model_specs()
    m3b = models["llama_3_2_3b"]
    acct = TrafficAccountant(m3b)
    tables = build_calibrated_tables(m3b.num_layers, seed=42)
    greedy = GreedyHullSolver(
        num_layers=m3b.num_layers,
        layer_module_bytes=acct.layer_module_bytes,
        delta_e_gen=tables.delta_e_gen,
        delta_e_agt=tables.delta_e_agt,
    )
    min_b = m3b.num_layers * float(np.sum(acct.layer_module_bytes[:, 0]))
    max_b = m3b.num_layers * float(np.sum(acct.layer_module_bytes[:, 2]))
    bud = min_b + 0.40 * (max_b - min_b)
    beta, used_b = greedy.solve(bud, d_t=0.5)
    assert used_b <= bud + 1e-6
    assert beta.shape == (m3b.num_layers, 5)
