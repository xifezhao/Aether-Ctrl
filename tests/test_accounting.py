"""Unit tests for Section 3.2 exact traffic and RAM accounting (Eqs. 2–4)."""

import numpy as np

from aether_ctrl.accounting import TrafficAccountant
from aether_ctrl.simulator import load_model_specs


def test_kv_proj_fraction_matches_paper():
    models = load_model_specs()
    llama3b = models["llama_3_2_3b"]
    frac = llama3b.kv_proj_fraction_of_layer()
    # Paper states ~6.3% of per-layer linear weights for Llama-3.2-3B-Instruct
    assert 0.055 < frac < 0.075


def test_phi_ram_algebraic_equivalence():
    """Verify Eq. (4): Phi_tot(beta, S) <= Phi_RAM(S) <=> M_embed + Phi_W + Phi_KV^store + M_rt <= M_avail."""
    models = load_model_specs()
    acct = TrafficAccountant(models["llama_3_2_3b"])
    beta = np.full((acct.L, 5), 3, dtype=np.int64)
    seq_len = 2048
    m_avail_gib = 3.5

    phi_tot = acct.phi_tot(beta, seq_len, sparse_ratio=0.5)
    phi_ram = acct.phi_ram(seq_len, m_avail_gib, sparse_ratio=0.5)
    lhs_margin = phi_ram - phi_tot

    rhs_margin = m_avail_gib * (1024**3) - acct.resident_working_set_bytes(beta, seq_len)
    assert np.isclose(lhs_margin, rhs_margin, rtol=1e-9, atol=1e-3)


def test_monotonic_traffic_bounds():
    models = load_model_specs()
    acct = TrafficAccountant(models["llama_3_2_3b"])
    p_min = acct.phi_min(2048)
    p_max = acct.phi_max(2048)
    assert p_min < p_max
    beta_mid = np.full((acct.L, 5), 3, dtype=np.int64)
    assert p_min < acct.phi_tot(beta_mid, 2048) < p_max
