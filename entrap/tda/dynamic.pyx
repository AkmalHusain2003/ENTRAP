# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# References: Bauer (2021); Sleator & Tarjan (1983), DOI 10.1016/0022-0000(83)90006-5.

import numpy as np
cimport numpy as cnp
from libc.stdlib cimport malloc, free
from libc.math cimport isfinite

from entrap.tda.distance cimport metric_code, validate_points, distance_rows
from entrap.tda.mst cimport prim_mst_arrays
from entrap.tda.entropy cimport entropy_from_indexed_values

cnp.import_array()

cdef class _LinkCutTree:
    cdef Py_ssize_t node_count
    cdef Py_ssize_t* left
    cdef Py_ssize_t* right
    cdef Py_ssize_t* parent
    cdef Py_ssize_t* max_node
    cdef Py_ssize_t* scratch
    cdef unsigned char* reverse
    cdef double* value

    def __cinit__(self, Py_ssize_t node_count):
        cdef Py_ssize_t i
        self.node_count = node_count
        self.left = NULL
        self.right = NULL
        self.parent = NULL
        self.max_node = NULL
        self.scratch = NULL
        self.reverse = NULL
        self.value = NULL
        if node_count < 0:
            raise ValueError("node_count cannot be negative")
        if node_count == 0:
            return

        self.left = <Py_ssize_t*>malloc(node_count * sizeof(Py_ssize_t))
        self.right = <Py_ssize_t*>malloc(node_count * sizeof(Py_ssize_t))
        self.parent = <Py_ssize_t*>malloc(node_count * sizeof(Py_ssize_t))
        self.max_node = <Py_ssize_t*>malloc(node_count * sizeof(Py_ssize_t))
        self.scratch = <Py_ssize_t*>malloc(node_count * sizeof(Py_ssize_t))
        self.reverse = <unsigned char*>malloc(node_count * sizeof(unsigned char))
        self.value = <double*>malloc(node_count * sizeof(double))
        if (self.left == NULL or self.right == NULL or self.parent == NULL or
                self.max_node == NULL or self.scratch == NULL or
                self.reverse == NULL or self.value == NULL):
            raise MemoryError()

        for i in range(node_count):
            self.left[i] = -1
            self.right[i] = -1
            self.parent[i] = -1
            self.max_node[i] = i
            self.scratch[i] = 0
            self.reverse[i] = 0
            self.value[i] = -float("inf")

    def __dealloc__(self):
        if self.left != NULL:
            free(self.left)
        if self.right != NULL:
            free(self.right)
        if self.parent != NULL:
            free(self.parent)
        if self.max_node != NULL:
            free(self.max_node)
        if self.scratch != NULL:
            free(self.scratch)
        if self.reverse != NULL:
            free(self.reverse)
        if self.value != NULL:
            free(self.value)

    cdef inline bint _is_aux_root(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t p = self.parent[x]
        return p == -1 or (self.left[p] != x and self.right[p] != x)

    cdef inline Py_ssize_t _better_node(self, Py_ssize_t a,
                                         Py_ssize_t b) noexcept:
        if self.value[a] > self.value[b] or (
                self.value[a] == self.value[b] and a > b):
            return a
        return b

    cdef inline void _pull(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t best = x
        cdef Py_ssize_t child
        child = self.left[x]
        if child != -1:
            best = self._better_node(best, self.max_node[child])
        child = self.right[x]
        if child != -1:
            best = self._better_node(best, self.max_node[child])
        self.max_node[x] = best

    cdef inline void _apply_reverse(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t temp
        if x == -1:
            return
        temp = self.left[x]
        self.left[x] = self.right[x]
        self.right[x] = temp
        self.reverse[x] = 1 - self.reverse[x]

    cdef inline void _push(self, Py_ssize_t x) noexcept:
        if self.reverse[x]:
            self._apply_reverse(self.left[x])
            self._apply_reverse(self.right[x])
            self.reverse[x] = 0

    cdef void _rotate(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t p = self.parent[x]
        cdef Py_ssize_t g = self.parent[p]
        cdef Py_ssize_t direction = 1 if self.right[p] == x else 0
        cdef Py_ssize_t middle = self.left[x] if direction else self.right[x]
        cdef Py_ssize_t parent_direction

        if not self._is_aux_root(p):
            parent_direction = 1 if self.right[g] == p else 0
            if parent_direction:
                self.right[g] = x
            else:
                self.left[g] = x
        self.parent[x] = g

        if direction:
            self.left[x] = p
            self.right[p] = middle
        else:
            self.right[x] = p
            self.left[p] = middle
        self.parent[p] = x
        if middle != -1:
            self.parent[middle] = p
        self._pull(p)
        self._pull(x)

    cdef void _splay(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t top = 0
        cdef Py_ssize_t current = x
        cdef Py_ssize_t p, g
        self.scratch[top] = x
        top += 1
        while not self._is_aux_root(current):
            current = self.parent[current]
            self.scratch[top] = current
            top += 1
        while top > 0:
            top -= 1
            self._push(self.scratch[top])

        while not self._is_aux_root(x):
            p = self.parent[x]
            if not self._is_aux_root(p):
                g = self.parent[p]
                if (self.right[p] == x) == (self.right[g] == p):
                    self._rotate(p)
                else:
                    self._rotate(x)
            self._rotate(x)

    cdef void _access(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t last = -1
        cdef Py_ssize_t current = x
        cdef Py_ssize_t next_node
        while current != -1:
            self._splay(current)
            next_node = self.parent[current]
            self.right[current] = last
            if last != -1:
                self.parent[last] = current
            self._pull(current)
            last = current
            current = next_node
        self._splay(x)

    cdef void _make_root(self, Py_ssize_t x) noexcept:
        self._access(x)
        self._apply_reverse(x)

    cdef Py_ssize_t _find_root(self, Py_ssize_t x) noexcept:
        cdef Py_ssize_t current
        self._access(x)
        current = x
        self._push(current)
        while self.left[current] != -1:
            current = self.left[current]
            self._push(current)
        self._splay(current)
        return current

    cdef bint connected(self, Py_ssize_t a, Py_ssize_t b) noexcept:
        if a == b:
            return True
        return self._find_root(a) == self._find_root(b)

    cdef void link(self, Py_ssize_t a, Py_ssize_t b) noexcept:
        self._make_root(a)
        if self._find_root(b) != a:
            self.parent[a] = b

    cdef bint cut(self, Py_ssize_t a, Py_ssize_t b) noexcept:
        self._make_root(a)
        self._access(b)
        if self.left[b] == a and self.right[a] == -1:
            self.left[b] = -1
            self.parent[a] = -1
            self._pull(b)
            return True
        return False

    cdef Py_ssize_t path_max_node(self, Py_ssize_t a,
                                  Py_ssize_t b) noexcept:
        self._make_root(a)
        self._access(b)
        return self.max_node[b]

    cdef void set_value(self, Py_ssize_t x, double value) noexcept:
        self._access(x)
        self.value[x] = value
        self._pull(x)

    cdef inline double get_value(self, Py_ssize_t x) noexcept:
        return self.value[x]


cdef class _DynamicMST:
    cdef Py_ssize_t total_vertices
    cdef Py_ssize_t node_count
    cdef Py_ssize_t free_count
    cdef Py_ssize_t active_count
    cdef Py_ssize_t* edge_u
    cdef Py_ssize_t* edge_v
    cdef Py_ssize_t* free_nodes
    cdef Py_ssize_t* active_nodes
    cdef Py_ssize_t* edge_positions
    cdef _LinkCutTree tree

    def __cinit__(self, Py_ssize_t total_vertices, parents, weights):
        cdef Py_ssize_t i, edge_node
        cdef Py_ssize_t[::1] parent_view
        cdef double[::1] weight_view
        self.total_vertices = total_vertices
        self.node_count = 0 if total_vertices == 0 else 2 * total_vertices - 1
        self.free_count = 0
        self.active_count = 0
        self.edge_u = NULL
        self.edge_v = NULL
        self.free_nodes = NULL
        self.active_nodes = NULL
        self.edge_positions = NULL
        self.tree = _LinkCutTree(self.node_count)

        if total_vertices < 0:
            raise ValueError("total_vertices cannot be negative")
        if total_vertices == 0:
            return

        self.edge_u = <Py_ssize_t*>malloc(self.node_count * sizeof(Py_ssize_t))
        self.edge_v = <Py_ssize_t*>malloc(self.node_count * sizeof(Py_ssize_t))
        self.free_nodes = <Py_ssize_t*>malloc(self.node_count * sizeof(Py_ssize_t))
        self.active_nodes = <Py_ssize_t*>malloc(self.node_count * sizeof(Py_ssize_t))
        self.edge_positions = <Py_ssize_t*>malloc(self.node_count * sizeof(Py_ssize_t))
        if (self.edge_u == NULL or self.edge_v == NULL or
                self.free_nodes == NULL or self.active_nodes == NULL or
                self.edge_positions == NULL):
            raise MemoryError()

        for i in range(self.node_count):
            self.edge_u[i] = -1
            self.edge_v[i] = -1
            self.edge_positions[i] = -1
        for i in range(total_vertices - 1):
            self.free_nodes[i] = total_vertices + i
        self.free_count = total_vertices - 1

        parent_view = parents
        weight_view = weights
        if parent_view.shape[0] > total_vertices or weight_view.shape[0] != parent_view.shape[0]:
            raise ValueError("initial MST arrays have incorrect lengths")
        for i in range(parent_view.shape[0]):
            if parent_view[i] >= 0:
                self._add_edge_node(parent_view[i], i, weight_view[i])

    def __dealloc__(self):
        if self.edge_u != NULL:
            free(self.edge_u)
        if self.edge_v != NULL:
            free(self.edge_v)
        if self.free_nodes != NULL:
            free(self.free_nodes)
        if self.active_nodes != NULL:
            free(self.active_nodes)
        if self.edge_positions != NULL:
            free(self.edge_positions)

    cdef void _add_edge_node(self, Py_ssize_t u, Py_ssize_t v,
                             double weight) except *:
        cdef Py_ssize_t edge_node
        if self.free_count <= 0:
            raise RuntimeError("internal MST edge-node capacity was exceeded")
        edge_node = self.free_nodes[self.free_count - 1]
        self.free_count -= 1
        self.tree.set_value(edge_node, weight)
        self.edge_u[edge_node] = u
        self.edge_v[edge_node] = v
        self.tree.link(u, edge_node)
        self.tree.link(edge_node, v)
        self.edge_positions[edge_node] = self.active_count
        self.active_nodes[self.active_count] = edge_node
        self.active_count += 1

    cdef void _remove_active_edge(self, Py_ssize_t edge_node) noexcept:
        cdef Py_ssize_t position = self.edge_positions[edge_node]
        cdef Py_ssize_t last
        self.active_count -= 1
        last = self.active_nodes[self.active_count]
        if position < self.active_count:
            self.active_nodes[position] = last
            self.edge_positions[last] = position
        self.edge_positions[edge_node] = -1

    cdef void insert_edge(self, Py_ssize_t u, Py_ssize_t v,
                          double weight) except *:
        cdef Py_ssize_t max_edge, old_u, old_v
        if not isfinite(weight) or weight < 0.0:
            raise ValueError("distance calculation produced an invalid value")

        if not self.tree.connected(u, v):
            self._add_edge_node(u, v, weight)
            return

        max_edge = self.tree.path_max_node(u, v)
        if max_edge < self.total_vertices or not isfinite(self.tree.get_value(max_edge)):
            raise RuntimeError("could not identify the maximum edge on the MST path")
        if weight < self.tree.get_value(max_edge):
            old_u = self.edge_u[max_edge]
            old_v = self.edge_v[max_edge]
            if not self.tree.cut(max_edge, old_u) or not self.tree.cut(max_edge, old_v):
                raise RuntimeError("failed to update the dynamic MST")
            self._remove_active_edge(max_edge)
            self.free_nodes[self.free_count] = max_edge
            self.free_count += 1
            self._add_edge_node(u, v, weight)

    cdef double entropy(self) noexcept:
        return entropy_from_indexed_values(
            self.tree.value, self.active_nodes, self.active_count
        )


def compute_sequential_entropy(initial_points, candidates,
                               candidate_indices, metric="euclidean"):
    cdef object initial_array = np.ascontiguousarray(initial_points, dtype=np.float64)
    cdef object candidate_array = np.ascontiguousarray(candidates, dtype=np.float64)
    cdef object indices_array = np.asarray(candidate_indices, dtype=np.intp)
    cdef object ordered_array
    cdef object combined_array
    cdef object parent_array
    cdef object weight_array
    cdef object result_array
    cdef double[:, ::1] combined
    cdef double[:, ::1] initial_view
    cdef Py_ssize_t[::1] parents
    cdef double[::1] weights
    cdef double[::1] result
    cdef Py_ssize_t n_initial, n_candidates, n_features
    cdef Py_ssize_t i, candidate_position, new_vertex
    cdef int code
    cdef _DynamicMST mst

    if initial_array.ndim != 2 or candidate_array.ndim != 2:
        raise ValueError("initial_points and candidates must be two-dimensional")
    if indices_array.ndim != 1:
        raise ValueError("candidate_indices must be one-dimensional")
    if initial_array.shape[1] != candidate_array.shape[1]:
        raise ValueError("cluster_points and candidates must have the same feature count")

    code = metric_code(metric)
    n_initial = initial_array.shape[0]
    n_candidates = indices_array.shape[0]
    n_features = initial_array.shape[1]

    if n_candidates == 0:
        return np.empty(0, dtype=np.float64)
    if n_features == 0:
        raise ValueError("point arrays must contain at least one feature")
    if np.any(indices_array < 0) or np.any(indices_array >= candidate_array.shape[0]):
        raise IndexError("candidate index is outside the candidate array")

    ordered_array = np.ascontiguousarray(candidate_array[indices_array], dtype=np.float64)
    combined_array = np.empty((n_initial + n_candidates, n_features), dtype=np.float64)
    if n_initial:
        combined_array[:n_initial] = initial_array
    combined_array[n_initial:] = ordered_array
    combined = combined_array
    validate_points(combined)

    parent_array = np.empty(n_initial, dtype=np.intp)
    weight_array = np.empty(n_initial, dtype=np.float64)
    parents = parent_array
    weights = weight_array
    initial_view = combined[:n_initial, :]
    prim_mst_arrays(initial_view, code, parents, weights)

    mst = _DynamicMST(n_initial + n_candidates, parent_array, weight_array)
    result_array = np.empty(n_candidates, dtype=np.float64)
    result = result_array

    for candidate_position in range(n_candidates):
        new_vertex = n_initial + candidate_position
        for i in range(new_vertex):
            mst.insert_edge(i, new_vertex,
                            distance_rows(combined, i, new_vertex, code))
        result[candidate_position] = mst.entropy()

    return result_array
