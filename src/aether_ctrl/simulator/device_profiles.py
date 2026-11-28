"""Generalized Android device profile and YAML configuration loaders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from ..accounting import ModelSpec


@dataclass(frozen=True)
class DeviceProfile:
    """Complete physical, thermal, memory, and I/O profile of an Android handset."""

    key: str
    display_name: str
    soc_class: str
    has_odpm: bool
    has_adpf: bool
    ram_total_gib: float
    ram_avail_gib: float
    os_page_size_bytes: int
    rlimit_memlock_mib: float
    ambient_temp_c: float
    initial_skin_temp_c: float
    initial_junc_temp_c: float
    t_skin_max_c: float
    t_skin_throttle_c: float
    t_junc_max_c: float
    r_js_k_per_w: float
    r_sa_k_per_w: float
    c_j_j_per_k: float
    c_s_j_per_k: float
    p_idle_w: float
    p_act_w: float
    e_mem_j_per_gb: float
    e_cmp_j_per_token_base: float
    wakeup_overhead_w: float
    opps: Tuple[Tuple[float, float], ...]  # ((freq_ghz, bw_gb_s), ...)
    ufs_read_bw_mb_s: float
    ui_refresh_hz: int

    @property
    def e_mem_j_per_byte(self) -> float:
        return self.e_mem_j_per_gb / float(1024**3)

    @property
    def max_bw_bytes_s(self) -> float:
        return self.opps[0][1] * float(1024**3)

    @classmethod
    def from_dict(cls, key: str, d: Dict) -> "DeviceProfile":
        opps = tuple((float(f), float(bw)) for f, bw in d["opps"])
        return cls(
            key=key,
            display_name=str(d["display_name"]),
            soc_class=str(d["soc_class"]),
            has_odpm=bool(d["has_odpm"]),
            has_adpf=bool(d["has_adpf"]),
            ram_total_gib=float(d["ram_total_gib"]),
            ram_avail_gib=float(d["ram_avail_gib"]),
            os_page_size_bytes=int(d["os_page_size_bytes"]),
            rlimit_memlock_mib=float(d["rlimit_memlock_mib"]),
            ambient_temp_c=float(d["ambient_temp_c"]),
            initial_skin_temp_c=float(d["initial_skin_temp_c"]),
            initial_junc_temp_c=float(d["initial_junc_temp_c"]),
            t_skin_max_c=float(d["t_skin_max_c"]),
            t_skin_throttle_c=float(d["t_skin_throttle_c"]),
            t_junc_max_c=float(d["t_junc_max_c"]),
            r_js_k_per_w=float(d["r_js_k_per_w"]),
            r_sa_k_per_w=float(d["r_sa_k_per_w"]),
            c_j_j_per_k=float(d["c_j_j_per_k"]),
            c_s_j_per_k=float(d["c_s_j_per_k"]),
            p_idle_w=float(d["p_idle_w"]),
            p_act_w=float(d["p_act_w"]),
            e_mem_j_per_gb=float(d["e_mem_j_per_gb"]),
            e_cmp_j_per_token_base=float(d["e_cmp_j_per_token_base"]),
            wakeup_overhead_w=float(d["wakeup_overhead_w"]),
            opps=opps,
            ufs_read_bw_mb_s=float(d["ufs_read_bw_mb_s"]),
            ui_refresh_hz=int(d["ui_refresh_hz"]),
        )


def _default_config_dir() -> Path:
    # Navigate from src/aether_ctrl/simulator/device_profiles.py -> repo_root/configs
    return Path(__file__).resolve().parents[3] / "configs"


def load_device_profiles(config_path: Path | str | None = None) -> Dict[str, DeviceProfile]:
    path = Path(config_path) if config_path else _default_config_dir() / "devices.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {k: DeviceProfile.from_dict(k, v) for k, v in raw["devices"].items()}


def load_model_specs(config_path: Path | str | None = None) -> Dict[str, ModelSpec]:
    path = Path(config_path) if config_path else _default_config_dir() / "models.yaml"
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return {k: ModelSpec.from_dict(k, v) for k, v in raw["models"].items()}


def load_controller_config(config_path: Path | str | None = None) -> Dict:
    path = Path(config_path) if config_path else _default_config_dir() / "controller_default.yaml"
    with path.open("r", encoding="utf-8") as f:
        return dict(yaml.safe_load(f))
