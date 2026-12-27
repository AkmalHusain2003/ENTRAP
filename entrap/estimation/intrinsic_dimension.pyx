# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# Method reference: Facco et al. (2017), DOI 10.1038/s41598-017-11873-y.
import numpy as np
cimport numpy as cnp
from sklearn.linear_model import LinearRegression
cnp.import_array()


def _mu_from_condensed_stream(cnp.ndarray[double, ndim=1] condensed, Py_ssize_t N):
    """Compute TWENN ratios in one pass over condensed pairwise distances."""
    cdef Py_ssize_t i, j, k = 0
    cdef double value
    cdef double[::1] values = condensed
    cdef cnp.ndarray[double, ndim=1] min1 = np.full(N, 1.7976931348623157e308, dtype=np.float64)
    cdef cnp.ndarray[double, ndim=1] min2 = np.full(N, 1.7976931348623157e308, dtype=np.float64)
    cdef double[::1] min1_view = min1
    cdef double[::1] min2_view = min2
    cdef cnp.ndarray[double, ndim=1] mu = np.empty(N, dtype=np.float64)
    cdef double[::1] mu_view = mu

    with nogil:
        for i in range(N - 1):
            for j in range(i + 1, N):
                value = values[k]
                k += 1

                if value < min1_view[i]:
                    min2_view[i] = min1_view[i]
                    min1_view[i] = value
                elif value < min2_view[i]:
                    min2_view[i] = value

                if value < min1_view[j]:
                    min2_view[j] = min1_view[j]
                    min1_view[j] = value
                elif value < min2_view[j]:
                    min2_view[j] = value

        for i in range(N):
            if min1_view[i] > 1e-12:
                mu_view[i] = min2_view[i] / min1_view[i]
            else:
                mu_view[i] = 1.0
    return mu


def _mu_from_distance_blocks(cnp.ndarray X, Py_ssize_t N,
                             Py_ssize_t max_rows=128,
                             Py_ssize_t max_working_bytes=16777216):
    """Compute exact TWENN ratios from bounded row blocks of Euclidean distances."""
    from scipy.spatial.distance import cdist
    cdef Py_ssize_t block_rows = max(1, min(max_rows, max_working_bytes // max(8 * N, 8)))
    cdef Py_ssize_t start, stop
    cdef cnp.ndarray[double, ndim=1] mu = np.empty(N, dtype=np.float64)
    cdef object distances
    cdef object r1, r2
    cdef bint sanitize = True
    cdef double max_abs, safe_limit

    # Normal finite feature matrices produce finite Euclidean distances. Avoid
    # an O(N^2) sanitization scan on this common path; retain sentinel handling
    # for NaN/Inf or extreme values that could overflow squared differences.
    if np.isfinite(X).all():
        max_abs = float(np.max(np.abs(X)))
        safe_limit = np.sqrt(np.finfo(np.float64).max / max(1, 4 * X.shape[1]))
        sanitize = max_abs > safe_limit

    for start in range(0, N, block_rows):
        stop = min(N, start + block_rows)
        distances = cdist(X[start:stop], X, metric='euclidean')
        # Match the compiled original's strict-minimum scan: NaN/+Inf values
        # never replace DBL_MAX sentinels, and the diagonal is excluded.
        if sanitize:
            np.nan_to_num(distances, copy=False,
                          nan=1.7976931348623157e308,
                          posinf=1.7976931348623157e308,
                          neginf=1.7976931348623157e308)
        local_rows = np.arange(stop - start)
        global_cols = np.arange(start, stop)
        distances[local_rows, global_cols] = 1.7976931348623157e308
        distances.partition(1, axis=1)
        r1 = distances[:, 0]
        r2 = distances[:, 1]
        mu[start:stop] = np.divide(r2, r1, out=np.ones(stop - start, dtype=np.float64), where=r1 > 1e-12)
        del distances, r1, r2
    return mu

def estimate_intrinsic_dimension_twenn(cnp.ndarray X, bint X_is_dist=False,
                                       bint use_memmap=True, temp_dir=None):
    cdef Py_ssize_t N = X.shape[0]
    cdef Py_ssize_t i, j
    cdef double r1, r2, value
    cdef cnp.ndarray[double, ndim=1] mu = np.empty(N, dtype=np.float64)
    cdef double[::1] mu_view = mu
    cdef cnp.ndarray[double, ndim=1] condensed

    if N < 3:
        return 1.0

    if X_is_dist:
        dist = np.asarray(X, dtype=np.float64)
        for i in range(N):
            r1 = r2 = 1.7976931348623157e308
            for j in range(N):
                if j == i:
                    continue
                value = dist[i, j]
                if value < r1:
                    r2, r1 = r1, value
                elif value < r2:
                    r2 = value
            mu_view[i] = r2 / r1 if r1 > 1e-12 else 1.0
    else:
        from scipy.spatial.distance import pdist
        if use_memmap:
            # Bounded-memory row blocks replace the former scalar memmap scan.
            # This avoids both an N x N allocation and disk-backed random access.
            mu = _mu_from_distance_blocks(np.ascontiguousarray(X, dtype=np.float64), N)
        else:
            condensed = np.asarray(pdist(X, metric='euclidean'), dtype=np.float64)
            mu = _mu_from_condensed_stream(condensed, N)
            del condensed

    order = np.argsort(mu)
    Femp = np.arange(N, dtype=np.float64) / N
    log_mu = np.log(mu[order] + 1e-12).reshape(-1, 1)
    neg_log = -np.log(1.0 - Femp + 1e-12).reshape(-1, 1)
    lr = LinearRegression(fit_intercept=False)
    lr.fit(log_mu, neg_log)
    d_hat = float(lr.coef_[0][0])
    max_dim = float(X.shape[1] if not X_is_dist else N)
    return float(np.clip(d_hat, 1.0, max_dim))
