# ENTRAP 1.1.1.dev1 — Scaling Optimization Validation

This development build introduces the exact shared-edge multi-K H0/MSF summary engine. It does not alter the ENTRAP statistical model or its public default parameters.

## What changed

- Builds the maximum-K undirected kNN edge table once.
- Stores the first directed-neighbour rank for each undirected edge.
- Computes each edge filtration value once.
- Sorts the maximum-K edge family once.
- Reuses that stable ordering for every requested K.
- Uses a Kruskal/Union-Find sweep that implicitly constructs the maximum spanning forest for each K while calculating the H0 summary.
- Retains the previous multi-K kernel as `topology.multiscale_graph_statistics_reference()`.

The full selected graph and full selected merge tree are still constructed by the existing code. Leiden CPM continues to receive the full selected-K graph. No approximate nearest neighbours, approximate MST, reduced Monte Carlo count, or altered significance threshold is introduced.

## Exactness checks

- 1,000 randomized graph datasets were compared in both vertex-filtration and mutual-reachability modes: 2,000 graph-filtration comparisons passed.
- Regression cases include random point clouds, duplicate coordinates, zero-distance edges, quantized density values, fully tied density values, unsorted scale lists, and component-count monotonicity.
- End-to-end Blobs and Two Moons comparisons matched the reference kernel for labels, core labels, cluster count, selected K, `m_star`, adjusted p-values, component counts, and recursive tree structure.
- Baseline v1.1.0.dev1 regression suite: **235 passed, 5 skipped**. The five skipped tests required `igraph` and `leidenalg`, which were not installed in that baseline build environment. The H0 engine does not change the Leiden input graph or Leiden implementation.

## Kernel benchmark

Environment: Linux x86_64, Python 3.13, GCC `-O3`, five timing repetitions.

Input preparation and kNN construction were performed before timing. The measurements include the multi-K edge-table construction, edge filtration calculation, ordering, and all scale sweeps. They exclude null-cloud generation, density estimation, recursive tree construction, Leiden, and global membership resampling.

| Filtration | Reference median | Optimized median | Speed-up |
|---|---:|---:|---:|
| Vertex filtration (`mreach=False`) | 0.2882 s | 0.1041 s | 2.77x |
| Mutual reachability (`mreach=True`) | 0.2932 s | 0.1149 s | 2.55x |

Benchmark dimensions:

- `N = 32,000`
- `D = 5`
- `K_max = 21`
- Graph scales = `{6, 9, 13, 17, 21}`

These are kernel-level results, not an end-to-end ENTRAP fit speed-up. Overall speed-up will be smaller because kNN queries, null generation, stability, recursive nodes, and Leiden still contribute runtime.

## Complexity

Let `E_max <= N*K_max` denote the unique edge count in the maximum-K graph and `M` the number of graph scales. The shared edge table and filtration ordering cost approximately

\[
O(NK_{\max}\log(NK_{\max}) + E_{\max}D + E_{\max}\log E_{\max}).
\]

The per-scale filtered Union-Find sweeps cost

\[
O(M(N + E_{\max}\alpha(N))).
\]

For fixed low-dimensional `D`, fixed `K_max`, and fixed `M`, the multi-K H0 kernel is sorting-dominated and behaves near `O(N log N)`. This does not make the entire ENTRAP fit worst-case `O(N log N)`. Exact kNN, null simulations, resampling, recursive hierarchy depth, and Leiden retain data-dependent costs.

## Reproducibility

The reference kernel can be selected temporarily for parity experiments:

```python
from entrap import topology

optimized = topology.multiscale_graph_statistics
try:
    topology.multiscale_graph_statistics = (
        topology.multiscale_graph_statistics_reference
    )
    # Run a reference experiment here.
finally:
    topology.multiscale_graph_statistics = optimized
```

For reproducible performance comparisons, record the ENTRAP version, Python/NumPy/SciPy/Cython versions, compiler, CPU, seed, data representation, graph scales, and filtration mode.


## Exact scaling changes in 1.1.1.dev1

- TwoNN intrinsic dimension reuses the first two cached exact Euclidean neighbour distances when they are non-zero. Duplicate/zero-distance cases retain the legacy query path.
- `KnnGraph.order` is computed lazily because the main estimator does not consume the density ordering.
- Membership overlap matching uses integer-label counting while preserving reference-basin order and first-maximum tie behaviour.
- Global membership runs use isolated spawned processes when Leiden is enabled and available, multiple workers fit the memory budget, and process execution is enabled. The main process creates samples and per-run seeds in a deterministic order, and results are accumulated in submission order.
- `profile_report_` records stage timings and counters. Worker timings are cumulative CPU elapsed times across workers and can exceed the global-membership wall time.
- An exact shared global KD-tree subset-query option is retained as experimental (`shared_spatial_index=True`) but disabled by default. In a local N=10,000, D=5, 80%-subset benchmark, it was slower than building a local cKDTree, so it is not presented as a speed optimization.

### Validation performed

- Full regression suite passes (see the release validation output).
- Exact subset kNN was compared against local cKDTree queries, including boundary-tie fallback.
- Cached TwoNN was compared against the original independent query.
- Vectorized overlap matching was compared against the previous set-intersection rule.
- Spawn-process membership was smoke-tested with shared input memory and ordered results; actual Leiden C++ optimization inside worker processes must still be verified in an environment with `igraph` and `leidenalg` installed.
- Shared-index performance was benchmarked separately and left opt-in because it was slower for the tested subset workload.


## v1.1.1.dev1 validation results

The current development tree was tested with all five Cython extensions imported:

- Full suite: **244 passed, 5 skipped** (249 total).
- All five extensions (`_topology`, `_density`, `_null`, `_halo`, `_membership`) compiled successfully with `python setup.py build_ext --inplace`.
- A platform-specific wheel `entrap-1.1.1.dev1` was built successfully in the Linux/Python 3.13 environment.
- The process-based membership path passed spawn/shared-memory and deterministic process-versus-thread result tests. Those tests do not invoke a real Leiden optimization inside workers.
- `igraph` is not installed in this audit environment, so the five Leiden-dependent integration tests were skipped. A full process-isolated Leiden run must be verified on the target Colab environment.
- Profiling correctly reports an empty timing/counter dictionary when `profile=False`.
- A 38,000-point, five-dimensional benchmark found cached TwoNN evaluation at 0.001704 s versus 0.166559 s for an independent exact cKDTree query (97.77x for that isolated repeated calculation).
- The exact shared global KD-tree subset query was slower than local KD-tree construction: 1.640745 s versus 0.391447 s for 80% subsets at N=38,000, D=5, K=22. It therefore remains disabled by default.

The TwoNN speed-up is the cost of one repeated intrinsic-dimension query, not an end-to-end fit speed-up. No M44 catalogue was available in this environment, so no total runtime claim is made for the user's 38,000-row dataset.


## Rust edge-filtration null kernel

The hybrid backend now includes a Rust batch kernel for repeated edge-filtration
null sweeps. Python/NumPy still creates each block permutation in the original
order. Rust computes edge levels, applies the stable vertex/edge event ordering,
and evaluates the H0 union-find sweep. The Python wrapper bounds permutation
batch memory and passes the worker count resolved from ENTRAP's existing
parallel CPU/memory policy.

Validation is split into three levels:

1. `tests/test_rust_null.py` compares per-permutation maxima with the existing
   Cython merge-tree implementation, including tie-heavy cases.
2. The wrapper test verifies that the same NumPy random stream and block
   permutation sequence reach the Rust kernel.
3. `benchmarks/benchmark_rust_null.py` compares the end-to-end Cython and Rust
   thresholds and reports runtime on the machine where it is executed.

A measured speedup is not claimed by this source package. Run the benchmark on
the target Colab runtime and the actual cluster dataset. The Rust parity CI job
runs the full test suite with Rust selected; the Python matrix job runs with
Cython selected so it does not require the optional Rust extension.
