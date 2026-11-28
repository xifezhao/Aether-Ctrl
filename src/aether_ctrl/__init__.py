"""AETHER-Ctrl: Throughput-Capped Predictive Bit-Width Control & Chain-DP Allocation."""

__version__ = "1.0.0"

from .accounting import (
    ELASTIC_MODULES_PER_LAYER,
    ModelSpec,
    TrafficAccountant,
    nu_meta_bits,
)
from .chain_dp import (
    ChainDPResult,
    ChainDPSolver,
    GreedyHullSolver,
)
from .difficulty import (
    DifficultyProxy,
    compute_calibrated_lambda_sw,
)
from .speculation import SelfSpeculationGate
from .thermal_control import (
    ADPFHeadroomMapper,
    BoundedPriorRLS,
    ThermalBudgetMapper,
    ThermalPriorBox,
    ThermalStabilityGuard,
    TwoStateRCModel,
)

__all__ = [
    "__version__",
    "ELASTIC_MODULES_PER_LAYER",
    "ModelSpec",
    "TrafficAccountant",
    "nu_meta_bits",
    "ChainDPResult",
    "ChainDPSolver",
    "GreedyHullSolver",
    "DifficultyProxy",
    "compute_calibrated_lambda_sw",
    "SelfSpeculationGate",
    "ADPFHeadroomMapper",
    "BoundedPriorRLS",
    "ThermalBudgetMapper",
    "ThermalPriorBox",
    "ThermalStabilityGuard",
    "TwoStateRCModel",
]
