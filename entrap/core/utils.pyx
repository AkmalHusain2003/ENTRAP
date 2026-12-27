# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# Supporting utilities; algorithm references are listed in README.md.

import gc
from functools import wraps

from entrap.core.constants import SUPPORTED_METRICS


def optimize_memory(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        gc.collect()
        return result
    return wrapper


def validate_metric(metric):
    if not isinstance(metric, str) or metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Metric '{metric}' not supported by the ENTRAP Cython H0 engine. "
            f"Supported metrics: {sorted(SUPPORTED_METRICS)}"
        )
    return metric


def validate_metric_params(metric, metric_params=None):
    """Reject metric parameters that differ from the implemented definitions."""
    params = dict(metric_params or {})
    if metric == 'minkowski':
        try:
            minkowski_p = float(params.get('p', 2.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Minkowski distance requires p=2 in the ENTRAP H0 engine.") from exc
        if minkowski_p != 2.0 or set(params) - {'p'}:
            raise ValueError("The ENTRAP H0 engine supports Minkowski distance only with p=2.")
    elif params:
        raise ValueError(
            "Custom metric_params are not supported by the ENTRAP H0 engine."
        )
    return params
