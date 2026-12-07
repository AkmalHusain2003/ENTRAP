"""Regression tests for defects found while auditing ENTRAP 1.1.1.dev1.

Each test was written to FAIL on the unpatched 1.1.1.dev1 tree and to pass after the fix.
They use only exact-equality oracles (the local cKDTree query, or the serial engine).
"""
import itertools

import numpy as np
import pytest

import entrap.graph as graph_module
import entrap.stability as stability
from entrap.config import EntrapConfig
from entrap.graph import (
    SharedSpatialIndex,
    _query_knn_euclidean,
    build_knn_graph,
    estimate_intrinsic_dim,
    estimate_intrinsic_dim_from_distances,
)
from entrap.leiden import has_leiden
from entrap.profiling import ExecutionProfiler

_HAS_NATIVE_FILTER = graph_module._HAS_DENSITY_NATIVE and hasattr(
    graph_module._density_native, "filter_subset_knn"
)
FILTER_BACKENDS = ["python"] + (["native"] if _HAS_NATIVE_FILTER else [])


@pytest.fixture(params=FILTER_BACKENDS)
def filter_backend(request, monkeypatch):
    """Run the shared-index test with the Python and the Cython candidate filter."""
    if request.param == "python":
        monkeypatch.setattr(graph_module, "_HAS_DENSITY_NATIVE", False)
    return request.param


# --------------------------------------------------------------------------------------
# 1. A proper subset with fewer than four points must never be queried on the global tree.
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("sample", [[3, 17, 40], [5, 6], [0, 49]])
def test_tiny_proper_subset_returns_local_neighbours(sample, filter_backend):
    X = np.random.default_rng(1).normal(size=(50, 3))
    sample = np.asarray(sample, dtype=np.int64)
    k = len(sample) - 1
    shared = SharedSpatialIndex(X)

    shared_dist, shared_idx = shared.query_subset(sample, k, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X[sample], k, workers=1)

    assert shared_idx.max() < len(sample), "neighbour ids must be local row numbers"
    np.testing.assert_array_equal(shared_idx, local_idx)
    np.testing.assert_array_equal(shared_dist, local_dist)


def test_whole_three_point_dataset_still_uses_the_global_tree():
    X = np.random.default_rng(2).normal(size=(3, 3))
    shared = SharedSpatialIndex(X)
    dist, idx = shared.query_subset(np.arange(3), 2, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X, 2, workers=1)
    np.testing.assert_array_equal(idx, local_idx)
    np.testing.assert_array_equal(dist, local_dist)
    assert shared.stats["local_fallbacks"] == 0


# --------------------------------------------------------------------------------------
# 2. Ties that straddle the k-th neighbour must trigger the local-tree fallback.
#
# Every cell below has a unique nearest neighbour at distance 1 and a pair of points at
# distance exactly 2, so with k = 2 the choice of the second neighbour is a pure tie.
# No two SELECTED neighbours share a distance, which is the only tie the original filter
# examined, and the cells are isolated, so only the boundary test can see the tie.
# --------------------------------------------------------------------------------------
def _cell_dataset(rng, n_cells=400, n_filler=1200):
    cell = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 2], [0, 0, -3]], dtype=np.float64
    )
    perms = list(itertools.permutations(range(3)))
    blocks = []
    for _ in range(n_cells):
        perm = perms[rng.integers(len(perms))]
        sign = rng.choice([-1.0, 1.0], size=3)
        origin = rng.integers(-10**6, 10**6, size=3).astype(np.float64) * 10.0
        blocks.append(cell[:, perm] * sign + origin)
    cells = np.vstack(blocks)  # signed permutations keep every distance exact
    filler = rng.uniform(-1e7, 1e7, size=(n_filler, 3))  # continuous: tie free
    return np.vstack([cells, filler]), len(cells)


@pytest.mark.parametrize("dropped_filler_fraction", [0.075, 0.45])
def test_tie_across_kth_boundary_is_not_certified_as_exact(
    dropped_filler_fraction, filter_backend
):
    """The dropped fraction sets the candidate-window width q, so the tied pair sits at a
    different position inside the window; neither position may escape detection."""
    rng = np.random.default_rng(11)
    X, n_cell_points = _cell_dataset(rng)
    n_filler = len(X) - n_cell_points
    dropped = rng.choice(
        n_filler, size=int(dropped_filler_fraction * n_filler), replace=False
    ) + n_cell_points
    sample = np.setdiff1d(np.arange(len(X)), dropped)
    shared = SharedSpatialIndex(X)

    shared_dist, shared_idx = shared.query_subset(sample, 2, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X[sample], 2, workers=1)

    np.testing.assert_array_equal(shared_dist, local_dist)
    np.testing.assert_array_equal(shared_idx, local_idx)
    assert shared.stats["tie_fallbacks"] == 1


def test_continuous_data_does_not_trigger_spurious_tie_fallbacks(filter_backend):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3000, 4))
    sample = np.sort(rng.choice(len(X), size=2400, replace=False))
    shared = SharedSpatialIndex(X)

    shared_dist, shared_idx = shared.query_subset(sample, 15, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X[sample], 15, workers=1)

    np.testing.assert_array_equal(shared_idx, local_idx)
    np.testing.assert_array_equal(shared_dist, local_dist)
    assert shared.stats["subset_queries"] == 1


# --------------------------------------------------------------------------------------
# 3. TwoNN from cached distances must not clamp the estimate to the column count (2).
# --------------------------------------------------------------------------------------
def test_cached_twonn_default_does_not_clamp_to_two_columns():
    X = np.random.default_rng(0).normal(size=(3000, 6))
    kd = build_knn_graph(X, 10, n_jobs=1).knn_dist[:, :2]
    direct = estimate_intrinsic_dim(X, workers=1)
    assert estimate_intrinsic_dim_from_distances(kd, max_dimension=6) == direct
    unclamped = estimate_intrinsic_dim_from_distances(kd)  # caller gave no ambient D
    assert unclamped > 2.0, "must not be silently clamped to the two distance columns"
    assert min(unclamped, 6.0) == direct  # same estimator, only the clamp differs


# --------------------------------------------------------------------------------------
# 4. Execution backends: guard, non-vacuous process/serial parity, and profiler counters.
# --------------------------------------------------------------------------------------
def _trivial_membership_inputs(n=40):
    X = np.random.default_rng(6).normal(size=(n, 3))
    graph = build_knn_graph(X, 6, n_jobs=1, store_knn=False)
    labels = np.zeros(n, dtype=np.int64)
    basins = {0: np.arange(n, dtype=np.int64)}
    return X, graph, labels, basins


@pytest.mark.parametrize(
    "use_leiden, expected_outer_workers", [(True, 1), (False, 2)]
)
def test_thread_membership_keeps_leiden_runs_serial(
    monkeypatch, use_leiden, expected_outer_workers
):
    X, graph, labels, basins = _trivial_membership_inputs()
    cfg = EntrapConfig.from_params(
        100, 0.05,
        {"P": 3, "stability_B": 1, "pi_runs": 4, "n_jobs": 2,
         "parallel_max_workers": 2, "parallel_memory_mb": 1024,
         "use_leiden": use_leiden, "allow_fallback": True,
         "membership_processes": False, "pi_full_stability": False},
    ).resolve(len(X))
    monkeypatch.setattr(stability, "has_leiden", lambda: True)
    seen = []
    original_map = stability.ordered_thread_map

    def recording_map(function, items, workers):
        seen.append(int(workers))
        return original_map(function, items, workers)

    monkeypatch.setattr(stability, "ordered_thread_map", recording_map)
    stability.compute_pi(graph, X, labels, basins, cfg, None, np.random.default_rng(0))
    assert seen == [expected_outer_workers]


@pytest.mark.skipif(not has_leiden(), reason="igraph/leidenalg required")
def test_process_membership_matches_serial_on_real_clusters_and_counts_once():
    """Unlike the 60-point smoke tests (min_cluster_size > N, so every tree is an
    immediate leaf and pi is identically zero) this fits real clusters through Leiden."""
    rng = np.random.default_rng(21)
    X = np.vstack([
        rng.normal([0, 0, 0], 0.5, size=(120, 3)),
        rng.normal([6, 0, 0], 0.5, size=(120, 3)),
    ])
    reference = np.r_[np.zeros(120, dtype=np.int64), np.ones(120, dtype=np.int64)]
    basins = {0: np.flatnonzero(reference == 0), 1: np.flatnonzero(reference == 1)}
    graph = build_knn_graph(X, 15, n_jobs=1, store_knn=False)
    # A single K scale (multi_k=False) keeps the Bonferroni family at M=1, so P=59 gives a
    # p-value floor of 2/(P+1) < alpha and clusters can actually be declared significant.
    # With the default multi-K family and P=19 the floor exceeds alpha: pi would be 0.
    base = {
        "P": 59, "stability_B": 4, "pi_runs": 6, "f": 0.8, "seed": 0,
        "multi_k": False, "pi_full_stability": False, "shared_spatial_index": True,
        "parallel_max_workers": 2, "parallel_memory_mb": 4096,
    }

    def run(**extra):
        cfg = EntrapConfig.from_params(10, 0.05, dict(base, **extra)).resolve(len(X))
        index = SharedSpatialIndex(X)
        profiler = ExecutionProfiler()
        out = stability.compute_pi(
            graph, X, reference, basins, cfg, None, np.random.default_rng(99),
            spatial_index=index, profiler=profiler,
        )
        return out, index, profiler.report()["counts"]

    serial, serial_index, _ = run(n_jobs=1, membership_processes=False)
    proc, _, proc_counts = run(n_jobs=2, membership_processes=True)

    assert proc_counts["membership_process_workers"] == 2
    assert serial[0].max() > 0.0, "the comparison must not be vacuous"
    np.testing.assert_array_equal(proc[0], serial[0])
    np.testing.assert_array_equal(proc[1], serial[1])
    # Worker counters are per-task increments, so their sum equals the serial totals.
    for name, value in serial_index.stats.items():
        assert proc_counts.get(f"membership_spatial_{name}", 0) == value, name
