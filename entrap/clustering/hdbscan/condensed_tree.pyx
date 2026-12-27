# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np
cimport numpy as cnp

cnp.import_array()

TREE_DTYPE = np.dtype([
    ("parent", np.intp),
    ("child", np.intp),
    ("lambda_val", np.float64),
    ("child_size", np.intp),
])


def condense_single_linkage(object linkage, int min_cluster_size):
    """Condense a binary single-linkage tree using HDBSCAN* pruning rules."""
    cdef cnp.ndarray[cnp.float64_t, ndim=2, mode="c"] hierarchy = np.ascontiguousarray(linkage, dtype=np.float64)
    cdef Py_ssize_t n = hierarchy.shape[0] + 1
    cdef Py_ssize_t root = 2 * n - 2
    cdef Py_ssize_t next_label = n + 1
    cdef Py_ssize_t i, j, node, left, right, left_count, right_count
    cdef Py_ssize_t num_points = n
    cdef double distance, lambda_value
    cdef cnp.ndarray[cnp.intp_t, ndim=1] relabel = np.full(2 * n - 1, -1, dtype=np.intp)
    cdef cnp.ndarray[cnp.uint8_t, ndim=1] ignore = np.zeros(2 * n - 1, dtype=np.uint8)
    cdef list node_list = [root]
    cdef list queue
    cdef list sub_nodes
    cdef list records = []
    cdef cnp.ndarray[cnp.intp_t, ndim=1] children
    cdef Py_ssize_t current

    if min_cluster_size < 2:
        raise ValueError("min_cluster_size must be at least 2")
    if hierarchy.shape[1] != 4:
        raise ValueError("single-linkage hierarchy must have four columns")
    if n <= 1:
        return np.empty(0, dtype=TREE_DTYPE)

    # Breadth-first ordering matches the cluster numbering convention used
    # by the reference HDBSCAN condensation procedure.
    i = 0
    while i < len(node_list):
        node = int(node_list[i])
        i += 1
        if node >= num_points:
            node_list.append(int(hierarchy[node - num_points, 0]))
            node_list.append(int(hierarchy[node - num_points, 1]))

    relabel[root] = num_points
    for node in node_list:
        if ignore[node] or node < num_points:
            continue

        left = <Py_ssize_t>hierarchy[node - num_points, 0]
        right = <Py_ssize_t>hierarchy[node - num_points, 1]
        distance = hierarchy[node - num_points, 2]
        lambda_value = (1.0 / distance) if distance > 0.0 else float("inf")
        left_count = <Py_ssize_t>hierarchy[left - num_points, 3] if left >= num_points else 1
        right_count = <Py_ssize_t>hierarchy[right - num_points, 3] if right >= num_points else 1

        if left_count >= min_cluster_size and right_count >= min_cluster_size:
            relabel[left] = next_label
            next_label += 1
            records.append((relabel[node], relabel[left], lambda_value, left_count))
            relabel[right] = next_label
            next_label += 1
            records.append((relabel[node], relabel[right], lambda_value, right_count))
            continue

        # Runt branches are emitted as point departures. The surviving large
        # branch continues under the same condensed cluster identifier.
        branches = []
        if left_count < min_cluster_size:
            branches.append(left)
        else:
            relabel[left] = relabel[node]
        if right_count < min_cluster_size:
            branches.append(right)
        else:
            relabel[right] = relabel[node]

        for branch in branches:
            queue = [branch]
            j = 0
            while j < len(queue):
                current = int(queue[j])
                j += 1
                ignore[current] = 1
                if current < num_points:
                    records.append((relabel[node], current, lambda_value, 1))
                else:
                    queue.append(int(hierarchy[current - num_points, 0]))
                    queue.append(int(hierarchy[current - num_points, 1]))

    result = np.empty(len(records), dtype=TREE_DTYPE)
    if records:
        result[:] = records
    return result
