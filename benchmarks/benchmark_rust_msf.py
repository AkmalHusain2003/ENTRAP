"""Compare the optional Rust H0/MSF kernel with the established Cython path."""
from __future__ import annotations

import argparse
import time

import numpy as np
from scipy.spatial import cKDTree

from entrap import topology


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=32000)
    parser.add_argument("--dimension", type=int, default=5)
    parser.add_argument("--kmax", type=int, default=21)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    rust = topology._rust_multiscale_msf_statistics
    if rust is None:
        raise SystemExit("Rust extension is not installed. Build it with maturin first.")
    if not topology.USING_CYTHON or topology._multiscale_msf_statistics is None:
        raise SystemExit("The benchmark requires the compiled Cython backend.")
    cython = topology._multiscale_msf_statistics

    rng = np.random.default_rng(20261206)
    x = np.ascontiguousarray(rng.normal(size=(args.n, args.dimension)))
    _, indices = cKDTree(x).query(x, k=args.kmax + 1, workers=-1)
    knn = np.empty((args.n, args.kmax), dtype=np.int64)
    for i in range(args.n):
        row = indices[i, indices[i] != i]
        knn[i] = row[:args.kmax]
    ell = np.ascontiguousarray(rng.normal(size=args.n))
    scales = np.unique(np.array([6, 9, 13, 17, args.kmax], dtype=np.int64))

    print(f"N={args.n}, D={args.dimension}, Kmax={args.kmax}, scales={scales.tolist()}")
    for mreach in (False, True):
        reference = topology.multiscale_graph_statistics_reference(
            x, knn, ell, scales, mreach=mreach
        )
        cython_result = cython(x, knn, ell, scales, mreach)
        rust_result = rust(x, knn, ell, scales, mreach)
        for actual in (cython_result, rust_result):
            np.testing.assert_allclose(actual[0], reference[0], rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(actual[1], reference[1])

        for name, fn in (
            ("Cython", lambda: cython(x, knn, ell, scales, mreach)),
            ("Rust", lambda: rust(x, knn, ell, scales, mreach)),
        ):
            samples = []
            for _ in range(args.repeats):
                start = time.perf_counter()
                fn()
                samples.append(time.perf_counter() - start)
            print(f"mreach={mreach} {name}: median={np.median(samples):.4f}s")


if __name__ == "__main__":
    main()
