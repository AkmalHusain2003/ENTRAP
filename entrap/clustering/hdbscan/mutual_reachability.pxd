# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.
cdef double reachability_value(double[:, ::1] points,
                               double[::1] core_distances,
                               Py_ssize_t i,
                               Py_ssize_t j,
                               int metric,
                               double alpha) except *
