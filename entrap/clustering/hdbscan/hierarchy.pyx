# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np
cimport numpy as cnp

cnp.import_array()


cdef Py_ssize_t _find(cnp.intp_t[::1] parent, Py_ssize_t node) noexcept nogil:
    cdef Py_ssize_t root = node
    cdef Py_ssize_t nxt
    while parent[root] != root:
        root = parent[root]
    while parent[node] != node:
        nxt = parent[node]
        parent[node] = root
        node = nxt
    return root


def build_single_linkage(object mst_edges, Py_ssize_t n_samples):
    """Convert weighted MST edges into a SciPy-style single-linkage tree."""
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] edges = np.ascontiguousarray(mst_edges, dtype=np.float64)
    cdef cnp.ndarray[cnp.intp_t, ndim=1] order = np.argsort(edges[:, 2]).astype(np.intp, copy=False)
    cdef cnp.ndarray[cnp.intp_t, ndim=1] parent = np.arange(2 * n_samples - 1, dtype=np.intp)
    cdef cnp.ndarray[cnp.intp_t, ndim=1] sizes = np.ones(2 * n_samples - 1, dtype=np.intp)
    cdef cnp.ndarray[cnp.float64_t, ndim=2] linkage = np.empty((max(n_samples - 1, 0), 4), dtype=np.float64)
    cdef cnp.intp_t[::1] parent_view = parent
    cdef cnp.intp_t[::1] size_view = sizes
    cdef double[:, ::1] edge_view = edges
    cdef double[:, ::1] link_view = linkage
    cdef Py_ssize_t i, u, v, ru, rv, node
    cdef double weight

    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if edges.shape[0] != max(n_samples - 1, 0):
        raise ValueError("An MST must contain exactly n_samples - 1 edges")
    if n_samples == 1:
        return linkage

    for i in range(n_samples - 1):
        u = <Py_ssize_t>edge_view[order[i], 0]
        v = <Py_ssize_t>edge_view[order[i], 1]
        weight = edge_view[order[i], 2]
        ru = _find(parent_view, u)
        rv = _find(parent_view, v)
        if ru == rv:
            raise ValueError("MST edge list contains a cycle")
        node = n_samples + i
        link_view[i, 0] = ru
        link_view[i, 1] = rv
        link_view[i, 2] = weight
        link_view[i, 3] = size_view[ru] + size_view[rv]
        parent_view[ru] = node
        parent_view[rv] = node
        parent_view[node] = node
        size_view[node] = size_view[ru] + size_view[rv]

    return linkage
