# cython: language_level=3
# Persistence-entropy declarations; see Chintakunta et al. (2015) in README.md.

cdef double entropy_from_indexed_values(double* values,
                                        Py_ssize_t* indices,
                                        Py_ssize_t count) noexcept
