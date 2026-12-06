"""Parity tests for the optional Rust multi-K H0 engine."""
import numpy as np
import pytest

from entrap import topology


rust_kernel = topology._rust_multiscale_msf_statistics
pytestmark = pytest.mark.skipif(
    rust_kernel is None,
    reason="Optional Rust extension is not installed.",
)


def _inputs(seed, n=180, dim=5, kmax=18):
    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(rng.normal(size=(n, dim)))
    from scipy.spatial import cKDTree
    _, idx = cKDTree(x).query(x, k=kmax + 1)
    idx = np.asarray(idx, dtype=np.int64)
    knn = np.empty((n, kmax), dtype=np.int64)
    for i in range(n):
        row = idx[i, idx[i] != i]
        if len(row) < kmax:
            _, extra = cKDTree(x).query(x[i], k=kmax + 2)
            row = np.asarray(extra)[np.asarray(extra) != i]
        knn[i] = row[:kmax]
    ell = np.ascontiguousarray(rng.normal(size=n))
    return x, knn, ell


@pytest.mark.parametrize("mreach", [False, True])
@pytest.mark.parametrize("seed", range(12))
def test_rust_matches_cython_reference(seed, mreach):
    x, knn, ell = _inputs(seed)
    scales = np.array([18, 3, 9, 14, 6], dtype=np.int64)
    expected = topology.multiscale_graph_statistics_reference(
        x, knn, ell, scales, mreach=mreach
    )
    actual = rust_kernel(x, knn, ell, scales, mreach)
    np.testing.assert_allclose(actual[0], expected[0], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(actual[1], expected[1])


def test_rust_rejects_invalid_scale():
    x, knn, ell = _inputs(71)
    with pytest.raises(ValueError):
        rust_kernel(x, knn, ell, np.array([knn.shape[1] + 1]), False)
