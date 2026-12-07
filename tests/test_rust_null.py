"""Parity tests for the batched Rust edge-filtration null kernel."""
import numpy as np
import pytest

from entrap import topology
from entrap.significance import prominence_null


rust_kernel = topology._rust_edge_null_maxima_batch
requires_rust = pytest.mark.skipif(
    rust_kernel is None,
    reason="Optional Rust extension is not installed.",
)


def _permutations(density, blocks, count, seed):
    rng = np.random.default_rng(seed)
    block_idx = [np.flatnonzero(blocks == value) for value in np.unique(blocks)]
    output = np.empty((count, len(density)), dtype=np.float64)
    for row in range(count):
        output[row] = density
        for idx in block_idx:
            if len(idx) > 1:
                output[row, idx] = density[rng.permutation(idx)]
    return output


def _reference_maxima(permutations, ea, eb, resid):
    maxima = np.empty(len(permutations), dtype=np.float64)
    for row, perm in enumerate(permutations):
        da, db = perm[ea], perm[eb]
        lo = np.minimum(da, db)
        hi = np.maximum(da, db)
        t = 0.5 * (hi - lo) + resid
        elev = lo + np.minimum(t, 0.0)
        persistence = topology.merge_tree_edges(perm, ea, eb, elev)[3]
        finite = persistence[np.isfinite(persistence)]
        maxima[row] = finite.max() if len(finite) else 0.0
    return maxima


@pytest.mark.parametrize("seed", range(8))
@requires_rust
def test_rust_edge_null_maxima_match_cython_reference(seed):
    rng = np.random.default_rng(seed)
    n = 96
    density = np.ascontiguousarray(rng.normal(size=n))
    edges = np.asarray(
        [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 7))],
        dtype=np.int64,
    )
    ea = np.ascontiguousarray(edges[:, 0])
    eb = np.ascontiguousarray(edges[:, 1])
    resid = np.ascontiguousarray(rng.normal(-0.2, 0.35, len(edges)))
    blocks = np.repeat(np.arange(8, dtype=np.int64), n // 8)
    permutations = _permutations(density, blocks, 23, seed + 100)

    expected = _reference_maxima(permutations, ea, eb, resid)
    actual = rust_kernel(permutations, ea, eb, resid, 3)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


@requires_rust
def test_rust_edge_null_maxima_preserve_tie_ordering():
    n = 32
    density = np.resize(np.array([0.0, 0.0, 1.0, -1.0]), n)
    edges = np.asarray([(i, (i + 1) % n) for i in range(n)], dtype=np.int64)
    ea = np.ascontiguousarray(edges[:, 0])
    eb = np.ascontiguousarray(edges[:, 1])
    resid = np.resize(np.array([-0.2, -0.2, 0.0, 0.1]), n)
    blocks = np.repeat(np.arange(4, dtype=np.int64), n // 4)
    permutations = _permutations(density, blocks, 17, 7)

    expected = _reference_maxima(permutations, ea, eb, resid)
    actual = rust_kernel(permutations, ea, eb, resid, 2)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


@requires_rust
def test_rust_null_wrapper_matches_cython_threshold(monkeypatch):
    rng = np.random.default_rng(29)
    n = 120
    density = np.ascontiguousarray(rng.normal(size=n))
    edges = np.asarray(
        [(i, j) for i in range(n) for j in range(i + 1, min(n, i + 6))],
        dtype=np.int64,
    )
    ea, eb = edges[:, 0], edges[:, 1]
    resid = np.ascontiguousarray(rng.normal(-0.15, 0.2, len(edges)))
    blocks = np.repeat(np.arange(10, dtype=np.int64), n // 10)
    adjacency = [[] for _ in range(n)]
    for a, b in edges:
        adjacency[a].append(int(b))
        adjacency[b].append(int(a))

    monkeypatch.setenv("ENTRAP_BACKEND", "cython")
    expected = prominence_null(
        density, adjacency, blocks, 31, 0.1, np.random.default_rng(812),
        edges=edges, resid=resid, n_jobs=2,
    )
    monkeypatch.setenv("ENTRAP_BACKEND", "rust")
    actual = prominence_null(
        density, adjacency, blocks, 31, 0.1, np.random.default_rng(812),
        edges=edges, resid=resid, n_jobs=2,
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_rust_null_dispatch_preserves_numpy_permutations(monkeypatch):
    rng = np.random.default_rng(44)
    n = 48
    density = np.ascontiguousarray(rng.normal(size=n))
    edges = np.asarray([(i, (i + 1) % n) for i in range(n)], dtype=np.int64)
    ea = np.ascontiguousarray(edges[:, 0])
    eb = np.ascontiguousarray(edges[:, 1])
    resid = np.ascontiguousarray(rng.normal(-0.1, 0.2, len(edges)))
    blocks = np.repeat(np.arange(6, dtype=np.int64), n // 6)
    adjacency = [[] for _ in range(n)]
    for a, b in edges:
        adjacency[a].append(int(b))
        adjacency[b].append(int(a))

    monkeypatch.setenv("ENTRAP_BACKEND", "cython")
    expected = prominence_null(
        density, adjacency, blocks, 19, 0.1, np.random.default_rng(903),
        edges=edges, resid=resid, n_jobs=2,
    )
    captured = {}

    def fake_kernel(permutations, edge_a, edge_b, residual, n_threads):
        captured["permutations"] = permutations.copy()
        captured["threads"] = n_threads
        return _reference_maxima(permutations, edge_a, edge_b, residual)

    monkeypatch.setattr(topology, "_rust_edge_null_maxima_batch", fake_kernel)
    monkeypatch.setenv("ENTRAP_BACKEND", "rust")
    actual = prominence_null(
        density, adjacency, blocks, 19, 0.1, np.random.default_rng(903),
        edges=edges, resid=resid, n_jobs=2,
    )
    assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert captured["permutations"].shape == (19, n)
    assert captured["threads"] == 2


@requires_rust
def test_rust_edge_null_kernel_rejects_invalid_edge_indices():
    permutations = np.ones((2, 4), dtype=np.float64)
    ea = np.array([0], dtype=np.int64)
    eb = np.array([4], dtype=np.int64)
    resid = np.array([-1.0], dtype=np.float64)
    with pytest.raises(ValueError, match="edge endpoint"):
        rust_kernel(permutations, ea, eb, resid, 1)
