import argparse
import statistics
import time

import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

from entrap.tda import compute_sequential_persistence_entropy


def _reference_mst_deaths(points):
    distances = cdist(points, points, metric="euclidean")
    distances = distances.astype(np.float32).astype(np.float64)
    np.fill_diagonal(distances, 0.0)
    tree = minimum_spanning_tree(distances)
    return np.asarray(tree.data, dtype=np.float64)


def _entropy_from_deaths(deaths):
    values = np.asarray(deaths, dtype=np.float64)
    values = values[values > 1e-12]
    if values.size == 0:
        return 0.0
    probabilities = values / values.sum()
    return float(-np.sum(probabilities * np.log(probabilities + 1e-12)))


def benchmark_recomputed_mst(cluster, candidates, indices):
    values = np.empty(indices.size, dtype=np.float64)
    for position in range(indices.size):
        active = np.vstack((cluster, candidates[indices[: position + 1]]))
        values[position] = _entropy_from_deaths(_reference_mst_deaths(active))
    return values


def median_runtime(function, repeats):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples), result


def main():
    parser = argparse.ArgumentParser(
        description="Compare incremental Cython H0 with repeated SciPy MST reconstruction."
    )
    parser.add_argument("--cluster-size", type=int, default=250)
    parser.add_argument("--candidate-count", type=int, default=100)
    parser.add_argument("--features", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if min(args.cluster_size, args.features, args.repeats) < 1:
        parser.error("cluster-size, features, and repeats must be positive")
    if args.candidate_count < 1:
        parser.error("candidate-count must be positive")

    rng = np.random.default_rng(args.seed)
    cluster = np.ascontiguousarray(
        rng.normal(size=(args.cluster_size, args.features)), dtype=np.float64
    )
    candidates = np.ascontiguousarray(
        rng.normal(size=(args.candidate_count, args.features)), dtype=np.float64
    )
    indices = np.arange(args.candidate_count, dtype=np.int64)

    incremental = lambda: compute_sequential_persistence_entropy(
        cluster, candidates, indices, metric="euclidean", candidates_are_indices=True
    )[0]
    reference = lambda: benchmark_recomputed_mst(cluster, candidates, indices)

    incremental()
    reference()
    incremental_seconds, incremental_values = median_runtime(incremental, args.repeats)
    reference_seconds, reference_values = median_runtime(reference, args.repeats)
    np.testing.assert_allclose(incremental_values, reference_values, rtol=2e-7, atol=1e-8)

    speedup = reference_seconds / incremental_seconds if incremental_seconds else float("inf")
    print(f"Initial cluster:                 {args.cluster_size}")
    print(f"Candidates:                      {args.candidate_count}")
    print(f"Features:                        {args.features}")
    print(f"Cython incremental MST:          {incremental_seconds:.6f} s (median)")
    print(f"Repeated full MST (SciPy):       {reference_seconds:.6f} s (median)")
    print(f"Speedup vs. repeated MST:        {speedup:.2f}x")
    print("Sequential entropy comparison:   passed")


if __name__ == "__main__":
    main()
