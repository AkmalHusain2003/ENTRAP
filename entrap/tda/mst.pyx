# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# H0/MST reference: Bauer (2021), DOI 10.1007/s41468-021-00071-5.

import numpy as np
cimport numpy as cnp

from entrap.tda.distance cimport metric_code, validate_points, distance_rows

cnp.import_array()

cdef void prim_mst_arrays(double[:, ::1] points, int code,
                          Py_ssize_t[::1] parents, double[::1] weights) except *:
    cdef Py_ssize_t n = points.shape[0]
    cdef Py_ssize_t i, step, other, next_vertex
    cdef double next_weight, distance
    cdef cnp.ndarray selected_array = np.zeros(n, dtype=np.uint8)
    cdef unsigned char[::1] selected = selected_array

    if parents.shape[0] != n or weights.shape[0] != n:
        raise ValueError("MST output buffers have incorrect lengths")
    for i in range(n):
        parents[i] = -1
        weights[i] = 0.0 if i == 0 else float("inf")
    if n < 2:
        return

    for step in range(n):
        next_vertex = -1
        next_weight = float("inf")
        for i in range(n):
            if not selected[i] and weights[i] < next_weight:
                next_vertex = i
                next_weight = weights[i]
        if next_vertex < 0 or not np.isfinite(next_weight):
            raise ValueError("could not construct a finite spanning tree")

        selected[next_vertex] = 1
        for other in range(n):
            if not selected[other]:
                distance = distance_rows(points, next_vertex, other, code)
                if distance < weights[other]:
                    weights[other] = distance
                    parents[other] = next_vertex


def compute_h0_diagram(points, metric="euclidean"):
    cdef object data = np.ascontiguousarray(points, dtype=np.float64)
    cdef double[:, ::1] view = data
    cdef int code = metric_code(metric)
    cdef Py_ssize_t n = view.shape[0]
    cdef object parent_array = np.empty(n, dtype=np.intp)
    cdef object weight_array = np.empty(n, dtype=np.float64)
    cdef Py_ssize_t[::1] parents = parent_array
    cdef double[::1] weights = weight_array
    cdef object diagram
    cdef double[:, ::1] diagram_view
    cdef Py_ssize_t i

    validate_points(view)
    prim_mst_arrays(view, code, parents, weights)
    if n < 2:
        return np.zeros((1, 2), dtype=np.float64)

    diagram = np.zeros((n - 1, 2), dtype=np.float64)
    diagram_view = diagram
    for i in range(1, n):
        diagram_view[i - 1, 1] = weights[i]
    return diagram
