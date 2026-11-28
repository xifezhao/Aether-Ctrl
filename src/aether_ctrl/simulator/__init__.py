"""Physics-grounded multi-device Android smartphone simulator for AETHER-Ctrl."""

from .device_profiles import DeviceProfile, load_controller_config, load_device_profiles, load_model_specs
from .dvfs_governor import AndroidDVFSGovernor
from .foreground_jank import ForegroundJankModel
from .thermal_plant import AndroidThermalPlant
from .vm_pagefault import AndroidVMPageFaultModel
from .workload import MixedWorkloadStream, WorkloadStep

__all__ = [
    "DeviceProfile",
    "load_controller_config",
    "load_device_profiles",
    "load_model_specs",
    "AndroidDVFSGovernor",
    "ForegroundJankModel",
    "AndroidThermalPlant",
    "AndroidVMPageFaultModel",
    "MixedWorkloadStream",
    "WorkloadStep",
]
