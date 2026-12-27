# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# Persistence-entropy reference: Chintakunta et al. (2015), DOI 10.1016/j.patcog.2014.06.023.

from libc.math cimport log

cdef double LIFETIME_EPSILON = 1.0e-12

cdef double entropy_from_indexed_values(double* values,
                                        Py_ssize_t* indices,
                                        Py_ssize_t count) noexcept:
    cdef Py_ssize_t i, index
    cdef double total = 0.0, entropy = 0.0, lifetime, probability
    for i in range(count):
        index = indices[i]
        lifetime = values[index]
        if lifetime > LIFETIME_EPSILON:
            total += lifetime
    if total <= LIFETIME_EPSILON:
        return 0.0
    for i in range(count):
        index = indices[i]
        lifetime = values[index]
        if lifetime > LIFETIME_EPSILON:
            probability = lifetime / total
            entropy -= probability * log(probability + LIFETIME_EPSILON)
    return entropy


def persistence_entropy_from_weights(weights):
    cdef object array = weights
    cdef double[::1] view
    cdef Py_ssize_t i, n
    cdef double total = 0.0, entropy = 0.0, p
    import numpy as np
    array = np.ascontiguousarray(array, dtype=np.float64)
    view = array
    n = view.shape[0]
    for i in range(n):
        if view[i] > LIFETIME_EPSILON:
            total += view[i]
    if total <= LIFETIME_EPSILON:
        return 0.0
    for i in range(n):
        if view[i] > LIFETIME_EPSILON:
            p = view[i] / total
            entropy -= p * log(p + LIFETIME_EPSILON)
    return entropy
