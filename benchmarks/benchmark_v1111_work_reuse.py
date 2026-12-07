"""Benchmark exact work-reuse optimizations introduced in ENTRAP 1.1.1.dev1."""

from __future__ import annotations

import argparse
import statistics
import time
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from entrap.graph import (
    SharedSpatialIndex,
    _query_knn_euclidean,
    build_knn_graph,
    estimate_intrinsic_dim,
    estimate_intrinsic_dim_from_distances,
)


def _median_runtime(function, repeats):
    """Return the median runtime and final result of a deterministic benchmark callable."""
    times = []
    result = None
    for _ in range(repeats):
        started = time.perf_counter()
        result = function()
        times.append(time.perf_counter() - started)
    return statistics.median(times), result


def main():
    """Run cached-TwoNN and exact shared-index versus local-tree benchmarks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=38000)
    parser.add_argument("--dimensions", type=int, default=5)
    parser.add_argument("--k", type=int, default=22)
    parser.add_argument("--subset-fraction", type=float, default=0.8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    X = np.ascontiguousarray(
        rng.normal(size=(args.n, args.dimensions)), dtype=np.float64
    )
    started = time.perf_counter()
    graph = build_knn_graph(X, args.k, n_jobs=1, store_knn=True)
    graph_seconds = time.perf_counter() - started

    cached_time, cached_result = _median_runtime(
        lambda: estimate_intrinsic_dim_from_distances(
            graph.knn_dist[:, :2], max_dimension=args.dimensions
        ),
        args.repeats,
    )
    queried_time, queried_result = _median_runtime(
        lambda: estimate_intrinsic_dim(X, workers=1),
        args.repeats,
    )
    if cached_result != queried_result:
        raise RuntimeError("cached TwoNN differs from the independent exact query")

    subset_size = int(args.n * args.subset_fraction)
    subsets = [
        np.sort(rng.choice(args.n, size=subset_size, replace=False))
        for _ in range(args.repeats)
    ]
    shared = SharedSpatialIndex(X)
    shared_times = []
    local_times = []
    for subset in subsets:
        started = time.perf_counter()
        shared_dist, shared_idx = shared.query_subset(subset, args.k, workers=1)
        shared_times.append(time.perf_counter() - started)

        started = time.perf_counter()
        local_dist, local_idx = _query_knn_euclidean(X[subset], args.k, workers=1)
        local_times.append(time.perf_counter() - started)

        np.testing.assert_array_equal(shared_idx, local_idx)
        np.testing.assert_array_equal(shared_dist, local_dist)

    print(f"N={args.n} D={args.dimensions} K={args.k}")
    print(f"Initial local kNN graph build: {graph_seconds:.6f} s")
    print(
        "TwoNN from cached distances: "
        f"{cached_time:.6f} s; independent tree query: {queried_time:.6f} s; "
        f"speed-up: {queried_time / cached_time:.2f}x"
    )
    print(
        "Shared exact subset query median: "
        f"{statistics.median(shared_times):.6f} s"
    )
    print(
        "Local exact KD-tree median: "
        f"{statistics.median(local_times):.6f} s"
    )
    print("Shared spatial-index counters:", shared.stats)
    print("All shared/local kNN results matched exactly.")


if __name__ == "__main__":
    main()
