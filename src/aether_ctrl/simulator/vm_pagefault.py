"""Android virtual-memory page-cache reclamation, mlock, and madvise stall model.

Models Observation 3 (Section 2.4, Table 1) and Section 7.4 (Fig. 7b):
  - Page-aligned Base Slab (2-bit) vs. Refine Slab 3 and Refine Slab 4.
  - Under background app memory pressure (kswapd/lmkd), inactive clean Refine Slab
    pages are evicted back to UFS flash storage.
  - Synchronous upgrade touches evicted pages on the decode thread -> major page faults.
  - Async madvise(MADV_WILLNEED) overlaps UFS read-ahead with ongoing 2-bit decoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .device_profiles import DeviceProfile


@dataclass
class UpgradeFaultMetrics:
    decode_latency_ms: float
    major_faults: int
    evicted_bytes_read: float


class AndroidVMPageFaultModel:
    """Simulates OS page-cache residency and major page-fault stalls on precision upgrades."""

    def __init__(self, device: DeviceProfile, seed: int = 42) -> None:
        self.device = device
        self.rng = np.random.default_rng(seed)

    def simulate_upgrade_step(
        self,
        upgraded_bytes: float,
        base_step_latency_ms: float,
        pressure_level: str = "high",  # "idle" | "moderate" | "high"
        use_madvise: bool = True,
        use_mlock_base: bool = True,
        lead_time_s: float = 0.25,
    ) -> UpgradeFaultMetrics:
        """Simulate a single decode step where `upgraded_bytes` of Refine Slabs are enabled."""
        if upgraded_bytes <= 0.0:
            return UpgradeFaultMetrics(base_step_latency_ms, 0, 0.0)

        # Fraction of idle Refine Slab pages evicted by kswapd/lmkd
        evict_frac_map = {
            "idle": 0.0,
            "moderate": 0.35,
            "high": 0.82,
        }
        if pressure_level not in evict_frac_map:
            raise ValueError(f"Unknown pressure_level={pressure_level}")

        # Tight RAM devices (e.g. Device C 6 GiB) experience stronger reclamation
        ram_factor = 1.15 if self.device.ram_total_gib <= 8.0 else 0.90
        evict_frac = float(np.clip(evict_frac_map[pressure_level] * ram_factor, 0.0, 0.95))
        evicted_bytes = upgraded_bytes * evict_frac

        # Async madvise(MADV_WILLNEED) prefetches pages ahead of pointer commit
        if use_madvise and evicted_bytes > 0.0:
            # Prefetch bandwidth is capped by UFS sequential read minus concurrent background I/O
            bg_io_factor = 0.72 if pressure_level == "high" else 0.88
            prefetched_bytes = (
                self.device.ufs_read_bw_mb_s * (1024**2) * bg_io_factor * max(lead_time_s, 0.05)
            )
            # Residual synchronous faults due to concurrent flash contention (~1.5-4% when lead >= 1s)
            res_mean = 0.022 if lead_time_s >= 0.8 else 0.075
            residual_frac = float(np.clip(self.rng.normal(res_mean, res_mean * 0.35), 0.005, 0.12))
            sync_fault_bytes = max(evicted_bytes - prefetched_bytes, evicted_bytes * residual_frac)
        else:
            sync_fault_bytes = evicted_bytes

        # If Base Slab is not mlocked under high pressure, occasional minor base faults add jitter
        base_jitter_ms = 0.0 if use_mlock_base else float(self.rng.exponential(4.5 if pressure_level == "high" else 1.0))

        # Major page faults count
        major_faults = int(round(sync_fault_bytes / self.device.os_page_size_bytes))

        # Synchronous UFS random-read + kernel fault-handling latency
        # Effective sync fault throughput is much lower than sequential UFS BW due to 4K/16K random traps
        sync_bw_bytes_s = self.device.ufs_read_bw_mb_s * (1024**2) * 0.28
        io_stall_ms = (sync_fault_bytes / max(sync_bw_bytes_s, 1.0)) * 1000.0
        # Per-fault trap overhead (~18 us/fault) + heavy-tailed flash queue jitter
        trap_ms = major_faults * 0.018
        tail_jitter = float(self.rng.lognormal(mean=0.0, sigma=0.22)) if major_faults > 0 else 1.0

        total_latency_ms = base_step_latency_ms + (io_stall_ms + trap_ms) * tail_jitter + base_jitter_ms
        return UpgradeFaultMetrics(
            decode_latency_ms=float(total_latency_ms),
            major_faults=major_faults,
            evicted_bytes_read=float(sync_fault_bytes),
        )
