# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* membership assignment follows the condensed hierarchy; see Campello et al. (2015).

import numpy as np
cimport numpy as cnp
from libc.math cimport isfinite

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


cdef void _union(cnp.intp_t[::1] parent,
                 cnp.intp_t[::1] size,
                 Py_ssize_t left,
                 Py_ssize_t right) noexcept nogil:
    cdef Py_ssize_t a = _find(parent, left)
    cdef Py_ssize_t b = _find(parent, right)
    if a == b:
        return
    if size[a] < size[b]:
        parent[a] = b
        size[b] += size[a]
    else:
        parent[b] = a
        size[a] += size[b]


def assign_labels_and_probabilities(object condensed_tree,
                                    object selected_clusters,
                                    object deaths):
    """Assign flat labels and HDBSCAN membership strengths."""
    tree = np.asarray(condensed_tree)
    selected = set(int(x) for x in selected_clusters)
    death_values = np.asarray(deaths, dtype=np.float64)

    if tree.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)

    root_cluster = int(tree["parent"].min())
    maximum_node = max(int(tree["parent"].max()), int(tree["child"].max()))
    parent = np.arange(maximum_node + 1, dtype=np.intp)
    size = np.ones(maximum_node + 1, dtype=np.intp)
    parent_view = parent
    size_view = size

    for row in tree:
        child = int(row["child"])
        if child not in selected:
            _union(parent_view, size_view, int(row["parent"]), child)

    ordered_selected = sorted(selected)
    label_map = {cluster: label for label, cluster in enumerate(ordered_selected)}
    labels = np.full(root_cluster, -1, dtype=np.intp)
    for point in range(root_cluster):
        cluster = _find(parent_view, point)
        labels[point] = label_map.get(cluster, -1)

    probabilities = np.zeros(root_cluster, dtype=np.float64)
    for row in tree:
        point = int(row["child"])
        if point >= root_cluster:
            continue
        label = int(labels[point])
        if label < 0:
            continue
        selected_cluster = ordered_selected[label]
        max_lambda = death_values[selected_cluster] if selected_cluster < death_values.size else 0.0
        point_lambda = float(row["lambda_val"])
        if max_lambda == 0.0 or not isfinite(point_lambda):
            probabilities[point] = 1.0
        else:
            probabilities[point] = min(point_lambda, max_lambda) / max_lambda

    return labels, probabilities
