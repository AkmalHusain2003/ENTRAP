# cython: language_level=3
cdef int metric_code(object metric) except -1
cdef void validate_points(double[:, ::1] points) except *
cdef double distance_rows(double[:, ::1] points, Py_ssize_t row_a,
                          Py_ssize_t row_b, int code) except *
