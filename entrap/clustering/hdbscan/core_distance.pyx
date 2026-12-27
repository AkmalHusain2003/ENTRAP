# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np
cimport numpy as cnp

from entrap.tda.distance cimport metric_code, validate_points, distance_rows_raw

cnp.import_array()


def compute_core_distances(object X, int min_samples, object metric="euclidean"):
    """Compute HDBSCAN core distances using the contrib min_samples convention.

    The reference implementation queries min_samples + 1 neighbors because
    the query includes the sample itself. Therefore the selected sorted index
    is min_samples.
    """
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] points = np.ascontiguousarray(X, dtype=np.float64)
    cdef double[:, ::1] view = points
    cdef Py_ssize_t n = points.shape[0]
    cdef Py_ssize_t i, j
    cdef int code = metric_code(metric)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] row = np.empty(n, dtype=np.float64)
    cdef double[::1] row_view = row
    cdef cnp.ndarray[cnp.float64_t, ndim=1] core = np.empty(n, dtype=np.float64)

    if points.ndim != 2 or n == 0:
        raise ValueError("HDBSCAN requires a non-empty 2D feature matrix")
    if points.shape[1] == 0:
        raise ValueError("HDBSCAN requires at least one feature")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if min_samples >= n:
        raise ValueError(
            "min_samples must be smaller than the number of samples; "
            "the reference query requires min_samples + 1 neighbors"
        )

    validate_points(view)
    for i in range(n):
        for j in range(n):
            row_view[j] = distance_rows_raw(view, i, j, code)
        core[i] = np.partition(row, min_samples)[min_samples]
    return core
