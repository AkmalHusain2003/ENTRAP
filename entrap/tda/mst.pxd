# cython: language_level=3
# H0/MST declarations; see Bauer (2021) in README.md.

cdef void prim_mst_arrays(double[:, ::1] points, int code,
                          Py_ssize_t[::1] parents, double[::1] weights) except *
