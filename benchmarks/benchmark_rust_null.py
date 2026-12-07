"""Compare batched Rust edge-null sweeps with the established Cython path."""
import argparse
import time

import numpy as np

from entrap import topology
from entrap.significance import prominence_null


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=12000)
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--permutations", type=int, default=49)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if not topology.USING_CYTHON:
        raise RuntimeError("Build the Cython extensions before running this benchmark.")
    if topology._rust_edge_null_maxima_batch is None:
        raise RuntimeError("Build the Rust extension before running this benchmark.")

    rng = np.random.default_rng(20261207)
    density = np.ascontiguousarray(rng.normal(size=args.n))
    edge_rows = np.repeat(np.arange(args.n, dtype=np.int64), args.k)
    offsets = rng.integers(1, min(args.n, args.k + 1), size=len(edge_rows))
    edge_cols = (edge_rows + offsets) % args.n
    edges = np.column_stack((np.minimum(edge_rows, edge_cols), np.maximum(edge_rows, edge_cols)))
    edges = np.unique(edges, axis=0)
    ea = np.ascontiguousarray(edges[:, 0], dtype=np.int64)
    eb = np.ascontiguousarray(edges[:, 1], dtype=np.int64)
    resid = np.ascontiguousarray(rng.normal(-0.2, 0.25, len(edges)))
    blocks = np.arange(args.n, dtype=np.int64) // max(1, args.k * 4)
    adjacency = [[] for _ in range(args.n)]
    for a, b in edges:
        adjacency[a].append(int(b))
        adjacency[b].append(int(a))

    results = {}
    for backend in ("cython", "rust"):
        import os
        os.environ["ENTRAP_BACKEND"] = backend
        start = time.perf_counter()
        value = prominence_null(
            density, adjacency, blocks, args.permutations, 0.1,
            np.random.default_rng(20261207), edges=edges, resid=resid,
            n_jobs=args.workers,
        )
        results[backend] = (time.perf_counter() - start, value)

    print(f"N={args.n:,} E={len(edges):,} P={args.permutations} workers={args.workers}")
    for backend, (elapsed, value) in results.items():
        print(f"{backend:>8}: {elapsed:.3f} s  tau={value:.12g}")
    print(f"speedup: {results['cython'][0] / results['rust'][0]:.3f}x")
    if not np.isclose(results["cython"][1], results["rust"][1], rtol=1e-12, atol=1e-12):
        raise SystemExit("Backend outputs failed numerical parity.")


if __name__ == "__main__":
    main()
