# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

from libc.math cimport fmax

from entrap.tda.distance cimport distance_rows_raw

cdef double reachability_value(double[:, ::1] points,
                               double[::1] core_distances,
                               Py_ssize_t i,
                               Py_ssize_t j,
                               int metric,
                               double alpha) except *:
    cdef double raw = distance_rows_raw(points, i, j, metric)
    return fmax(fmax(core_distances[i], core_distances[j]), raw / alpha)
