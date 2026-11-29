"""End-to-end determinism, power-paradox verification, and 5-device generalization tests."""

import numpy as np

from aether_ctrl.calibration import build_calibrated_tables
from aether_ctrl.controller import run_closed_loop_simulation
from aether_ctrl.simulator import load_controller_config, load_device_profiles, load_model_specs


def test_power_paradox_and_pacing_benefit():
    """Verify Observation 1: uncapped 2-bit does not lower power vs 4-bit, whereas paced 2-bit does."""
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()
    dev_a = devices["device_a_pixel_odpm"]
    m3b = models["llama_3_2_3b"]
    tables = build_calibrated_tables(m3b.num_layers, seed=42)

    r_s4 = run_closed_loop_simulation("static_4bit_dvfs", dev_a, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)
    r_u2 = run_closed_loop_simulation("static_2bit_uncapped", dev_a, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)
    r_p2 = run_closed_loop_simulation("static_2bit_paced", dev_a, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)

    # Uncapped 2-bit has higher initial TPS but comparable or higher power than 4-bit
    assert r_u2.tps[0] > r_s4.tps[0] * 1.25
    assert r_u2.mean_rail_power_w >= r_s4.mean_rail_power_w * 0.95
    # Paced 2-bit lowers average rail power substantially
    assert r_p2.mean_rail_power_w < r_s4.mean_rail_power_w * 0.80


def test_multi_device_generalization_and_determinism():
    """Verify AETHER-Ctrl runs deterministically and reduces power across all 5 Android device profiles."""
    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()
    m3b = models["llama_3_2_3b"]
    tables = build_calibrated_tables(m3b.num_layers, seed=42)

    assert len(devices) >= 5
    for dev_key, dev in devices.items():
        method = "aether_rls" if dev.has_odpm else "aether_adpf"
        r1 = run_closed_loop_simulation(method, dev, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)
        r2 = run_closed_loop_simulation(method, dev, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)
        # Strict seed determinism
        assert np.allclose(r1.tps, r2.tps)
        assert np.allclose(r1.rail_power_w, r2.rail_power_w)
        # Theorem 1 upward switch bound over 300s (floor(300/60) + 1 = 6)
        assert r1.upward_switches <= 6
        # Universal thermal, power, and UI coexistence improvements across all 5 devices
        base = run_closed_loop_simulation("static_4bit_dvfs", dev, m3b, tables, ctrl_cfg, duration_s=300.0, seed=42)
        assert r1.mean_rail_power_w < base.mean_rail_power_w, f"Failed power reduction on {dev_key}"
        assert r1.peak_skin_c < base.peak_skin_c, f"Failed thermal reduction on {dev_key}"
        assert r1.mean_ui_jank_pct < base.mean_ui_jank_pct, f"Failed UI Jank reduction on {dev_key}"
        # On thermally constrained smartphones (Devices A-D), bit-width scaling also boosts Tokens/J
        if dev.soc_class != "tablet_large_chassis":
            assert r1.tokens_per_joule > base.tokens_per_joule, f"Failed energy gain on {dev_key}"


def test_context_sensitivity_and_ast_json_validator():
    """Verify long-context KV traffic tightens elastic bpw and AST/JSON validator handles types."""
    from aether_ctrl.calibration.real_gpu_eval import TOOL_CALL_BENCHMARK, _ast_match, _extract_json_obj

    assert len(TOOL_CALL_BENCHMARK) == 32
    sample = TOOL_CALL_BENCHMARK[0]["gold"]
    wrapped = "```json\n" + '{"name": "calendar.book", "arguments": {"title": "Core Sync", "date": "2026-12-03", "time": "09:30", "duration_min": 25, "room": "B4"}}' + "\n```"
    parsed = _extract_json_obj(wrapped)
    assert _ast_match(parsed, sample)
    assert not _ast_match({"name": "calendar.book", "arguments": {"title": "Wrong"}}, sample)

    devices = load_device_profiles()
    models = load_model_specs()
    ctrl_cfg = load_controller_config()
    dev_a = devices["device_a_pixel_odpm"]
    m3b = models["qwen2_5_3b"]
    tables = build_calibrated_tables(m3b.num_layers, seed=42)
    r_short = run_closed_loop_simulation("aether_rls", dev_a, m3b, tables, ctrl_cfg, duration_s=180.0, seed=42, context_len_override=512)
    r_long = run_closed_loop_simulation("aether_rls", dev_a, m3b, tables, ctrl_cfg, duration_s=180.0, seed=42, context_len_override=16384)
    assert r_long.mean_bpw <= r_short.mean_bpw + 1e-6
