import numpy as np

from entrap.config import EntrapConfig
from entrap.graph import (
    SharedSpatialIndex,
    _query_knn_euclidean,
    build_knn_graph,
    estimate_intrinsic_dim,
    estimate_intrinsic_dim_from_distances,
)
from entrap.profiling import ExecutionProfiler
from entrap.stability import _best_reference_overlap, compute_pi


def test_shared_spatial_index_matches_local_exact_knn():
    rng = np.random.default_rng(20261126)
    X = rng.normal(size=(1200, 5))
    sample = np.sort(rng.choice(len(X), size=960, replace=False))
    shared = SharedSpatialIndex(X)

    shared_dist, shared_idx = shared.query_subset(sample, 21, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X[sample], 21, workers=1)

    np.testing.assert_array_equal(shared_idx, local_idx)
    np.testing.assert_array_equal(shared_dist, local_dist)
    assert shared.stats["subset_queries"] == 1


def test_shared_spatial_index_falls_back_on_cutoff_ties():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(100, 3))
    X[:12] = 0.0
    sample = np.sort(np.arange(80, dtype=np.int64))
    shared = SharedSpatialIndex(X)

    shared_dist, shared_idx = shared.query_subset(sample, 5, workers=1)
    local_dist, local_idx = _query_knn_euclidean(X[sample], 5, workers=1)

    np.testing.assert_array_equal(shared_idx, local_idx)
    np.testing.assert_array_equal(shared_dist, local_dist)
    assert shared.stats["tie_fallbacks"] >= 1


def test_cached_twonn_matches_original_query_without_duplicate_distances():
    rng = np.random.default_rng(22)
    X = rng.normal(size=(500, 5))
    graph = build_knn_graph(X, 21, n_jobs=1, store_knn=True)

    from_cached = estimate_intrinsic_dim_from_distances(
        graph.knn_dist[:, :2], max_dimension=X.shape[1]
    )
    from_query = estimate_intrinsic_dim(X, workers=1)

    assert from_cached == from_query


def test_knn_graph_density_order_is_lazy_and_compatible():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(80, 3))
    graph = build_knn_graph(X, 8, n_jobs=1)

    assert graph._order_cache is None
    expected = np.argsort(-graph.density, kind="stable")
    np.testing.assert_array_equal(graph.order, expected)
    assert graph._order_cache is not None


def test_vectorized_reference_overlap_matches_set_formula():
    rng = np.random.default_rng(91)
    n = 200
    labels = rng.integers(-1, 5, size=n)
    ref_basins = {
        column: np.flatnonzero(labels == column)
        for column in range(5)
    }
    membership = np.full(n, -1, dtype=np.int32)
    for column, basin in enumerate(ref_basins.values()):
        membership[basin] = column

    sample = np.sort(rng.choice(n, size=130, replace=False))
    sampled_counts = np.bincount(
        membership[sample][membership[sample] >= 0], minlength=5
    )
    sub_basin = np.sort(rng.choice(sample, size=37, replace=False))

    best, overlap, intersections = _best_reference_overlap(
        sub_basin, membership, sampled_counts, 5
    )

    sample_set = set(map(int, sample))
    sub_set = set(map(int, sub_basin))
    old_best = -1
    old_overlap = 0.0
    for column, ref_basin in ref_basins.items():
        ref_subset = set(map(int, ref_basin)) & sample_set
        if not ref_subset:
            continue
        value = len(sub_set & ref_subset) / min(len(sub_set), len(ref_subset))
        if value > old_overlap:
            old_best = column
            old_overlap = value

    assert best == old_best
    assert overlap == old_overlap
    assert intersections[best] == len(sub_set & set(map(int, ref_basins[best])))


def test_profile_collector_returns_named_stage_timings():
    profiler = ExecutionProfiler(enabled=True)
    with profiler.measure("test_stage"):
        sum(range(100))
    profiler.increment("test_calls", 2)

    report = profiler.report()
    assert report["enabled"]
    assert report["timings_seconds"]["test_stage"] >= 0.0
    assert report["counts"]["test_calls"] == 2


def test_membership_process_backend_uses_spawn_and_shared_memory(monkeypatch):
    import entrap.stability as stability

    rng = np.random.default_rng(14)
    X = rng.normal(size=(60, 3))
    graph = build_knn_graph(X, 6, n_jobs=1, store_knn=False)
    cfg = EntrapConfig.from_params(
        min_cluster_size=100,
        significance=0.05,
        advanced={
            "P": 3,
            "stability_B": 1,
            "pi_runs": 2,
            "f": 0.8,
            "n_jobs": 2,
            "parallel_max_workers": 2,
            "parallel_memory_mb": 512,
            "use_leiden": True,
            "membership_processes": True,
            "pi_full_stability": False,
        },
    ).resolve(len(X))
    monkeypatch.setattr(stability, "has_leiden", lambda: True)

    spatial = SharedSpatialIndex(X)
    labels = np.zeros(len(X), dtype=np.int64)
    basins = {0: np.arange(len(X), dtype=np.int64)}
    profiler = ExecutionProfiler()

    pi, pi_pc, returned = compute_pi(
        graph,
        X,
        labels,
        basins,
        cfg,
        None,
        np.random.default_rng(123),
        spatial_index=spatial,
        profiler=profiler,
    )

    np.testing.assert_array_equal(returned, labels)
    assert pi.shape == (len(X),)
    assert pi_pc.shape == (len(X), 1)
    assert profiler.report()["counts"]["membership_process_workers"] == 2


def test_profile_disabled_excludes_all_stage_timings():
    from entrap import ENTRAP

    X = np.random.default_rng(5).normal(size=(40, 3))
    model = ENTRAP(
        min_cluster_size=100,
        significance=0.05,
        advanced={
            "use_leiden": False,
            "compute_pi": False,
            "P": 3,
            "stability_B": 1,
            "pi_runs": 1,
            "profile": False,
        },
    ).fit(X)

    assert model.profile_report_["enabled"] is False
    assert model.profile_report_["timings_seconds"] == {}
    assert model.profile_report_["counts"] == {}


def test_process_membership_and_thread_membership_are_deterministic(monkeypatch):
    import copy
    import entrap.stability as stability

    rng = np.random.default_rng(28)
    X = rng.normal(size=(72, 3))
    graph = build_knn_graph(X, 7, n_jobs=1, store_knn=False)
    labels = np.zeros(len(X), dtype=np.int64)
    basins = {0: np.arange(len(X), dtype=np.int64)}

    base = EntrapConfig.from_params(
        min_cluster_size=100,
        significance=0.05,
        advanced={
            "P": 3,
            "stability_B": 1,
            "pi_runs": 3,
            "f": 0.8,
            "n_jobs": 2,
            "parallel_max_workers": 2,
            "parallel_memory_mb": 768,
            "use_leiden": True,
            "membership_processes": True,
            "pi_full_stability": False,
        },
    ).resolve(len(X))
    monkeypatch.setattr(stability, "has_leiden", lambda: True)

    process_result = stability.compute_pi(
        graph, X, labels, basins, base, None, np.random.default_rng(777)
    )

    thread_cfg = copy.copy(base)
    thread_cfg.membership_processes = False
    thread_result = stability.compute_pi(
        graph, X, labels, basins, thread_cfg, None, np.random.default_rng(777)
    )

    np.testing.assert_array_equal(process_result[0], thread_result[0])
    np.testing.assert_array_equal(process_result[1], thread_result[1])
    np.testing.assert_array_equal(process_result[2], thread_result[2])
