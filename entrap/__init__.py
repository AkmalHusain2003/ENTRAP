"""ENTRAP: entropy-based topological rescue of ambiguous points."""

from entrap.estimator import ENTRAP
from entrap.pipeline.results import ENTRAP_Results
from entrap.pipeline.tracker import EntropyProgressTracker, EntropyProgress
from entrap.estimation.density_equalization import Density_Equalization_K
from entrap.pipeline.engine import Geometric_Persistence_Entropy_Engine
from entrap.core.memory import Memory_Manager
from entrap.core.constants import (
    RIDGE_EPSILON,
    K_MIN,
    K_MAX,
    DEK_Q_MIN,
    DEK_Q_MAX,
    K_PERCENTILE,
    M_MIN,
    PERSISTENCE_ENTROPY_PERCENTILE_FALLBACK,
    SUPPORTED_METRICS,
)

__version__ = "1.0.0"
__author__ = "Muhammad Akmal Husain"
__license__ = "MIT"

__all__ = [
    "ENTRAP",
    "ENTRAP_Results",
    "EntropyProgressTracker",
    "EntropyProgress",
    "Density_Equalization_K",
    "Geometric_Persistence_Entropy_Engine",
    "Memory_Manager",
]
