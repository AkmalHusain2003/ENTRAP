# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# Method references: Bauer (2021) for H0/MST and Chintakunta et al. (2015) for persistence entropy.

import numpy as np
cimport numpy as cnp

from entrap.core.constants import PERSISTENCE_ENTROPY_PERCENTILE_FALLBACK
from entrap.core.kernels import compute_persistence_entropy_typed
from entrap.tda.distance import supports_metric
from entrap.tda.mst import compute_h0_diagram as _compute_h0_diagram
from entrap.tda.dynamic import compute_sequential_entropy as _compute_sequential_entropy

cnp.import_array()


def compute_h0_diagram(cnp.ndarray X, str metric='euclidean'):
    """Return finite H0 intervals from the Cython MST implementation."""
    cdef object points
    if not supports_metric(metric):
        raise ValueError("Metric '%s' is not supported by the ENTRAP H0 engine" % metric)
    points = np.ascontiguousarray(X, dtype=np.float64)
    return _compute_h0_diagram(points, metric)


def compute_persistence_entropy(cnp.ndarray diagram):
    if len(diagram) == 0:
        return 0.0
    return compute_persistence_entropy_typed(
        np.ascontiguousarray(diagram, dtype=np.float64)
    )


def compute_sequential_persistence_entropy(cnp.ndarray cluster_points,
                                            cnp.ndarray candidates,
                                            cnp.ndarray candidate_indices,
                                            str metric='euclidean',
                                            bint candidates_are_indices=False,
                                            bint use_memmap=True):
    """Evaluate entropy after each candidate using an incremental Cython MST.

    ``use_memmap`` is retained for API compatibility with the existing ENTRAP
    engine. The H0 computation uses bounded graph state and does not construct
    a dense pairwise-distance matrix.
    """
    cdef Py_ssize_t n_candidates = (
        len(candidate_indices) if candidates_are_indices else len(candidates)
    )
    cdef object points
    cdef object candidate_points
    cdef object indices
    cdef object entropy_values

    if not supports_metric(metric):
        raise ValueError("Metric '%s' is not supported by the ENTRAP H0 engine" % metric)

    if n_candidates == 0:
        return np.empty(0, dtype=np.float64), candidate_indices

    points = np.ascontiguousarray(cluster_points, dtype=np.float64)
    candidate_points = np.ascontiguousarray(candidates, dtype=np.float64)
    if candidates_are_indices:
        indices = np.ascontiguousarray(candidate_indices, dtype=np.intp)
    else:
        indices = np.arange(n_candidates, dtype=np.intp)

    entropy_values = _compute_sequential_entropy(
        points, candidate_points, indices, metric
    )
    return np.asarray(entropy_values, dtype=np.float64), candidate_indices


def detect_knee_with_kneed(cnp.ndarray[double, ndim=1] entropy_values,
                            double fallback_percentile=PERSISTENCE_ENTROPY_PERCENTILE_FALLBACK):
    cdef int n = entropy_values.shape[0]
    cdef int min_idx, auto_accept

    if n == 0:
        return 0
    if n == 1:
        return 1

    min_idx = int(np.argmin(entropy_values))
    auto_accept = min_idx + 1

    if min_idx == n - 1:
        return n

    post_entropy = entropy_values[min_idx:]
    if len(post_entropy) <= 2:
        return auto_accept

    try:
        from kneed import KneeLocator
        kneedle = KneeLocator(
            np.arange(len(post_entropy)),
            post_entropy,
            curve='concave',
            direction='increasing',
            online=True
        )
        if kneedle.knee is not None:
            return max(auto_accept, min(min_idx + int(kneedle.knee), n))
        threshold = np.percentile(post_entropy, fallback_percentile)
        return max(
            auto_accept,
            min(min_idx + int(np.sum(post_entropy <= threshold)), n)
        )
    except Exception:
        return auto_accept
