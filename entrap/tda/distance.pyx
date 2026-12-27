# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# Metric and H0 context: Bauer (2021), DOI 10.1007/s41468-021-00071-5.

import numpy as np
cimport numpy as cnp
from libc.math cimport fabs, sqrt, isfinite

cnp.import_array()

cdef enum:
    METRIC_EUCLIDEAN = 0
    METRIC_SQEUCLIDEAN = 1
    METRIC_CITYBLOCK = 2
    METRIC_CHEBYSHEV = 3
    METRIC_COSINE = 4
    METRIC_CORRELATION = 5
    METRIC_HAMMING = 6
    METRIC_JACCARD = 7
    METRIC_CANBERRA = 8
    METRIC_BRAYCURTIS = 9

cdef int metric_code(object metric) except -1:
    cdef str key
    if not isinstance(metric, str):
        raise TypeError("metric must be a string")
    key = metric.strip().lower()
    if key in ("euclidean", "l2", "minkowski"):
        return METRIC_EUCLIDEAN
    if key == "sqeuclidean":
        return METRIC_SQEUCLIDEAN
    if key in ("cityblock", "manhattan", "l1"):
        return METRIC_CITYBLOCK
    if key == "chebyshev":
        return METRIC_CHEBYSHEV
    if key == "cosine":
        return METRIC_COSINE
    if key == "correlation":
        return METRIC_CORRELATION
    if key == "hamming":
        return METRIC_HAMMING
    if key == "jaccard":
        return METRIC_JACCARD
    if key == "canberra":
        return METRIC_CANBERRA
    if key == "braycurtis":
        return METRIC_BRAYCURTIS
    raise ValueError("Unsupported H0 metric: %r" % metric)


def supports_metric(metric):
    try:
        metric_code(metric)
        return True
    except (TypeError, ValueError):
        return False

cdef void validate_points(double[:, ::1] points) except *:
    cdef Py_ssize_t i, j
    if points.shape[0] > 0 and points.shape[1] == 0:
        raise ValueError("point arrays must contain at least one feature")
    for i in range(points.shape[0]):
        for j in range(points.shape[1]):
            if not isfinite(points[i, j]):
                raise ValueError("point coordinates must all be finite")

cdef double distance_rows_raw(double[:, ::1] points, Py_ssize_t row_a,
                               Py_ssize_t row_b, int code) except *:
    cdef Py_ssize_t j, d = points.shape[1]
    cdef double x, y, difference, total = 0.0
    cdef double maximum = 0.0, dot = 0.0, norm_a = 0.0, norm_b = 0.0
    cdef double mean_a = 0.0, mean_b = 0.0
    cdef double denominator, numerator = 0.0, bray_denominator = 0.0
    cdef Py_ssize_t mismatches = 0, union_count = 0
    cdef double result

    if code == METRIC_CORRELATION:
        if d == 0:
            raise ValueError("correlation distance requires at least one feature")
        for j in range(d):
            mean_a += points[row_a, j]
            mean_b += points[row_b, j]
        mean_a /= d
        mean_b /= d

    for j in range(d):
        x = points[row_a, j]
        y = points[row_b, j]
        difference = fabs(x - y)

        if code == METRIC_EUCLIDEAN or code == METRIC_SQEUCLIDEAN:
            total += difference * difference
        elif code == METRIC_CITYBLOCK:
            total += difference
        elif code == METRIC_CHEBYSHEV:
            if difference > maximum:
                maximum = difference
        elif code == METRIC_COSINE:
            dot += x * y
            norm_a += x * x
            norm_b += y * y
        elif code == METRIC_CORRELATION:
            x -= mean_a
            y -= mean_b
            dot += x * y
            norm_a += x * x
            norm_b += y * y
        elif code == METRIC_HAMMING:
            if x != y:
                mismatches += 1
        elif code == METRIC_JACCARD:
            if x != 0.0 or y != 0.0:
                union_count += 1
            if (x != 0.0) != (y != 0.0):
                mismatches += 1
        elif code == METRIC_CANBERRA:
            denominator = fabs(x) + fabs(y)
            if denominator > 0.0:
                total += difference / denominator
        elif code == METRIC_BRAYCURTIS:
            numerator += difference
            bray_denominator += fabs(x + y)

    if code == METRIC_EUCLIDEAN:
        result = sqrt(total)
    elif code == METRIC_SQEUCLIDEAN or code == METRIC_CITYBLOCK:
        result = total
    elif code == METRIC_CHEBYSHEV:
        result = maximum
    elif code == METRIC_COSINE:
        if norm_a <= 0.0 or norm_b <= 0.0:
            result = 1.0
        else:
            result = 1.0 - dot / (sqrt(norm_a) * sqrt(norm_b))
            if result < 0.0:
                result = 0.0
            elif result > 2.0:
                result = 2.0
    elif code == METRIC_CORRELATION:
        if norm_a <= 0.0 or norm_b <= 0.0:
            raise ValueError("correlation distance is undefined for constant vectors")
        result = 1.0 - dot / (sqrt(norm_a) * sqrt(norm_b))
        if result < 0.0:
            result = 0.0
        elif result > 2.0:
            result = 2.0
    elif code == METRIC_HAMMING:
        result = 0.0 if d == 0 else <double>mismatches / d
    elif code == METRIC_JACCARD:
        result = 0.0 if union_count == 0 else <double>mismatches / union_count
    elif code == METRIC_CANBERRA:
        result = total
    elif code == METRIC_BRAYCURTIS:
        if bray_denominator == 0.0:
            raise ValueError("Bray-Curtis distance is undefined when both vectors sum to zero")
        result = numerator / bray_denominator
    else:
        raise ValueError("Invalid internal metric code")

    if not isfinite(result) or result < 0.0:
        raise ValueError("distance calculation produced a non-finite or negative value")

    return result

cdef double distance_rows(double[:, ::1] points, Py_ssize_t row_a,
                          Py_ssize_t row_b, int code) except *:
    cdef double result = distance_rows_raw(points, row_a, row_b, code)
    cdef float quantized = <float>result
    if not isfinite(quantized):
        raise ValueError("distance exceeds the float32 range used by the H0 reference")
    return <double>quantized
