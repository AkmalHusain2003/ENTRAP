# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np
cimport numpy as cnp
from libc.math cimport INFINITY

from entrap.tda.distance cimport metric_code
from entrap.clustering.hdbscan.mutual_reachability cimport reachability_value

cnp.import_array()


def compute_mutual_reachability_mst(object X, object core_distances,
                                    object metric="euclidean", double alpha=1.0):
    """Build the exact mutual-reachability MST with Prim's algorithm.

    The selected-edge order and strict-update tie handling mirror the standard
    HDBSCAN Prim procedure. Distances are evaluated on demand, so no dense
    pairwise matrix is retained.
    """
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] points = np.ascontiguousarray(X, dtype=np.float64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] core = np.ascontiguousarray(core_distances, dtype=np.float64)
    cdef double[:, ::1] view = points
    cdef double[::1] core_view = core
    cdef Py_ssize_t n = points.shape[0]
    cdef Py_ssize_t i, j, iteration, current_node, new_node
    cdef int code = metric_code(metric)
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] in_tree = np.zeros(n, dtype=np.uint8)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] current_distances = np.full(n, np.inf, dtype=np.float64)
    cdef cnp.ndarray[cnp.intp_t, ndim=1] current_sources = np.zeros(n, dtype=np.intp)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] edges = np.empty((max(n - 1, 0), 3), dtype=np.float64)
    cdef unsigned char[::1] in_tree_view = in_tree
    cdef double[::1] distance_view = current_distances
    cdef cnp.intp_t[::1] source_view = current_sources
    cdef double[:, ::1] edge_view = edges
    cdef double old_reachability, pair_distance, new_reachability
    cdef Py_ssize_t source_node, edge_pos = 0

    if n == 0:
        raise ValueError("Cannot construct an MST from an empty dataset")
    if core.shape[0] != n:
        raise ValueError("core_distances must have one value per sample")
    if alpha <= 0.0 or not np.isfinite(alpha):
        raise ValueError("alpha must be finite and strictly positive")
    if n == 1:
        return edges

    current_node = 0
    for iteration in range(n - 1):
        in_tree_view[current_node] = 1
        new_reachability = INFINITY
        source_node = 0
        new_node = -1

        for j in range(n):
            if in_tree_view[j]:
                continue

            old_reachability = distance_view[j]
            pair_distance = reachability_value(
                view, core_view, current_node, j, code, alpha
            )

            # Keep the first source on exact ties. This is important because
            # tied MST edges can induce different but equally valid hierarchies.
            if pair_distance < old_reachability:
                distance_view[j] = pair_distance
                source_view[j] = current_node
                if pair_distance < new_reachability:
                    new_reachability = pair_distance
                    source_node = current_node
                    new_node = j
            elif old_reachability < new_reachability:
                new_reachability = old_reachability
                source_node = source_view[j]
                new_node = j

        if new_node < 0 or not np.isfinite(new_reachability):
            raise RuntimeError("The mutual-reachability graph is disconnected")

        edge_view[edge_pos, 0] = source_node
        edge_view[edge_pos, 1] = new_node
        edge_view[edge_pos, 2] = new_reachability
        edge_pos += 1
        current_node = new_node

    return edges
