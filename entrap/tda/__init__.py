"""H0 persistence and entropy API.

H0/MST context: Bauer (2021); persistence entropy: Chintakunta et al. (2015).
See the scientific references in the project README.
"""

from .api import (
    compute_h0_diagram,
    compute_persistence_entropy,
    compute_sequential_persistence_entropy,
    detect_knee_with_kneed,
)
from .distance import supports_metric

__all__ = [
    "compute_h0_diagram",
    "compute_persistence_entropy",
    "compute_sequential_persistence_entropy",
    "detect_knee_with_kneed",
    "supports_metric",
]
