"""Mathematical invariant tests for Theorem 1 (thermal stability guards) and Bounded-Prior RLS."""

import numpy as np

from aether_ctrl.thermal_control import (
    BoundedPriorRLS,
    ThermalPriorBox,
    ThermalStabilityGuard,
)


def test_theorem1_dwell_guard_prevents_downgrade_within_dwell_window():
    """Verify Theorem 1 Part 1: If Eq. (15) passes, no Rule (b) downgrade triggers for m in [0..m_hys]."""
    box = ThermalPriorBox(a_min=0.95, a_max=0.995, r_min=5.0, r_max=14.0)
    t_a = 23.0
    t_hi = 42.5
    n_p = 60
    m_hys = 30
    guard = ThermalStabilityGuard(
        prior_box=box, t_ambient_c=t_a, t_hi_c=t_hi,
        horizon_steps=n_p, m_hys=m_hys,
        delta_p_max_w=0.40, delta_p_d_w=0.20, guard_mode="dwell",
    )

    # Test across true (a_true, R_true) inside Theta_th and starting temperatures
    for a_true in (0.95, 0.975, 0.995):
        for r_true in (5.0, 9.5, 14.0):
            for t0 in (28.0, 34.0, 39.0):
                p_up = 1.15
                if guard.can_upgrade(t0, p_up):
                    p_bar = p_up + guard.delta_p_d_w + guard.delta_p_max_w
                    t_cur = t0
                    for m in range(m_hys + 1):
                        assert not guard.should_downgrade(t_cur, p_bar), (
                            f"Downgrade triggered at m={m} despite Eq. (15) passing!"
                        )
                        t_cur = a_true * t_cur + (1.0 - a_true) * (t_a + r_true * p_bar)


def test_theorem1_steady_guard_eliminates_limit_cycles():
    """Verify Theorem 1 Part 2: If Eq. (16) passes, no Rule (b) downgrade triggers for any m >= 0."""
    box = ThermalPriorBox(a_min=0.95, a_max=0.995, r_min=5.0, r_max=14.0)
    t_a = 23.0
    t_hi = 42.5
    guard = ThermalStabilityGuard(
        prior_box=box, t_ambient_c=t_a, t_hi_c=t_hi,
        horizon_steps=60, m_hys=30,
        delta_p_max_w=0.40, delta_p_d_w=0.20, guard_mode="steady",
    )

    # Unsustainable power tier (T_inf^wc > T_hi) must be rejected by steady guard
    assert not guard.can_upgrade(28.0, p_up_w=1.50)

    # Sustainable power tier (T_inf^wc < T_hi) passes and never triggers downgrade over 500 steps
    p_up = 0.70
    assert guard.can_upgrade(28.0, p_up)
    p_bar = p_up + guard.delta_p_d_w + guard.delta_p_max_w
    t_cur = 28.0
    for _ in range(500):
        assert not guard.should_downgrade(t_cur, p_bar)
        t_cur = 0.96 * t_cur + 0.04 * (t_a + 14.0 * p_bar)


def test_bounded_prior_rls_stays_within_prior_box():
    """Verify bounded-prior RLS never drifts outside Theta_th even under constant-power excitation."""
    box = ThermalPriorBox(a_min=0.95, a_max=0.995, r_min=5.0, r_max=14.0)
    rls = BoundedPriorRLS(box, t_ambient_c=23.0, enable_guards=True)
    t_cur = 28.0
    for k in range(200):
        p_k = 3.2 if k < 100 else 2.2
        t_next = 0.985 * t_cur + 0.015 * (23.0 + 7.5 * p_k)
        a_h, r_h, _ = rls.update(t_cur, p_k, t_next)
        assert box.a_min - 1e-9 <= a_h <= box.a_max + 1e-9
        assert box.r_min - 1e-9 <= r_h <= box.r_max + 1e-9
        t_cur = t_next
