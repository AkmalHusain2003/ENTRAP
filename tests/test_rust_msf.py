"""Parity tests for the optional Rust multi-K H0 engine."""
import numpy as np
import pytest

from entrap import topology


rust_kernel = topology._rust_multiscale_msf_statistics
requires_rust = pytest.mark.skipif(
    rust_kernel is None,
    reason="Optional Rust extension is not installed.",
)


def _inputs(seed, n=180, dim=5, kmax=18):
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    x = np.ascontiguousarray(rng.normal(size=(n, dim)))
    _, indices = cKDTree(x).query(x, k=kmax + 1)
    knn = np.empty((n, kmax), dtype=np.int64)
    for i in range(n):
        row = indices[i, indices[i] != i]
        knn[i] = row[:kmax]
    ell = np.ascontiguousarray(rng.normal(size=n))
    return x, knn, ell


@pytest.mark.parametrize("mreach", [False, True])
@pytest.mark.parametrize("seed", range(12))
@requires_rust
def test_rust_matches_cython_reference(seed, mreach):
    x, knn, ell = _inputs(seed)
    scales = np.array([18, 3, 9, 14, 6], dtype=np.int64)
    expected = topology.multiscale_graph_statistics_reference(
        x, knn, ell, scales, mreach=mreach
    )
    actual = rust_kernel(x, knn, ell, scales, mreach)
    np.testing.assert_allclose(actual[0], expected[0], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(actual[1], expected[1])
    if topology.USING_CYTHON:
        optimized = topology._multiscale_msf_statistics(
            x, knn, ell, scales, bool(mreach)
        )
        np.testing.assert_allclose(actual[0], optimized[0], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(actual[1], optimized[1])


@pytest.mark.parametrize("mreach", [False, True])
@requires_rust
def test_rust_matches_tie_heavy_duplicate_coordinates(mreach):
    n, kmax = 48, 12
    x = np.zeros((n, 3), dtype=np.float64)
    knn = np.empty((n, kmax), dtype=np.int64)
    for i in range(n):
        knn[i] = [(i + j + 1) % n for j in range(kmax)]
    ell = np.resize(np.array([0.0, 0.0, 1.0, -1.0]), n)
    scales = np.array([12, 4, 8, 1], dtype=np.int64)
    expected = topology.multiscale_graph_statistics_reference(
        x, knn, ell, scales, mreach=mreach
    )
    actual = rust_kernel(x, knn, ell, scales, mreach)
    np.testing.assert_allclose(actual[0], expected[0], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(actual[1], expected[1])
    if topology.USING_CYTHON:
        optimized = topology._multiscale_msf_statistics(
            x, knn, ell, scales, bool(mreach)
        )
        np.testing.assert_allclose(actual[0], optimized[0], rtol=0.0, atol=1e-12)
        np.testing.assert_array_equal(actual[1], optimized[1])


@requires_rust
def test_rust_rejects_invalid_scale():
    x, knn, ell = _inputs(71)
    with pytest.raises(ValueError):
        rust_kernel(x, knn, ell, np.array([knn.shape[1] + 1]), False)


@requires_rust
def test_rust_rejects_invalid_neighbour_index():
    x, knn, ell = _inputs(72)
    knn[0, 0] = len(x)
    with pytest.raises(ValueError):
        rust_kernel(x, knn, ell, np.array([3]), False)


def test_rust_backend_is_default_and_cython_is_explicit(monkeypatch):
    x, knn, ell = _inputs(73)
    scales = np.array([4, 8, 12], dtype=np.int64)
    calls = []
    monkeypatch.setattr(
        topology,
        "_rust_multiscale_msf_statistics",
        lambda *args: calls.append(args) or (np.array([1.0]), np.array([1])),
    )
    monkeypatch.delenv("ENTRAP_BACKEND", raising=False)
    topology.multiscale_graph_statistics(x, knn, ell, scales)
    assert len(calls) == 1
    monkeypatch.setenv("ENTRAP_BACKEND", "cython")
    topology.multiscale_graph_statistics(x, knn, ell, scales)
    assert len(calls) == 1


def test_rust_backend_fails_loudly_when_extension_is_missing(monkeypatch):
    x, knn, ell = _inputs(74)
    monkeypatch.setattr(topology, "_rust_multiscale_msf_statistics", None)
    monkeypatch.delenv("ENTRAP_BACKEND", raising=False)
    with pytest.raises(ImportError, match="Rust MSF extension is unavailable"):
        topology.multiscale_graph_statistics(x, knn, ell, np.array([3]), False)
