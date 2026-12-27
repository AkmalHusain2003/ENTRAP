# Metric-kernel declarations used by the H0 engine; see Bauer (2021) in README.md.

cdef int metric_code(object metric) except -1
cdef void validate_points(double[:, ::1] points) except *
cdef double distance_rows_raw(double[:, ::1] points,
                              Py_ssize_t row_a,
                              Py_ssize_t row_b,
                              int code) except *
cdef double distance_rows(double[:, ::1] points,
                          Py_ssize_t row_a,
                          Py_ssize_t row_b,
                          int code) except *
