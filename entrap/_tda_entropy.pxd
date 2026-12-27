# cython: language_level=3
cdef double entropy_from_indexed_values(double* values,
                                        Py_ssize_t* indices,
                                        Py_ssize_t count) noexcept
