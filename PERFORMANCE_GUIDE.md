# ENTRAP 1.1.1.dev1: performance and profiling

This development build focuses on reducing repeated work while preserving the
statistical budgets and clustering definitions. It does not reduce `P`, `B`,
`pi_runs`, or change the null calibration and significance rules.

## Inspect the work performed by a fit

Profiling is enabled by default. After fitting, inspect `profile_report_`:

```python
model.fit(X)
report = model.profile_report_

print("Total fit:", report["total_fit_seconds"])
for stage, seconds in sorted(
    report["timings_seconds"].items(),
    key=lambda item: item[1],
    reverse=True,
):
    print(f"{stage:36s} {seconds:10.3f} s")

print("Counters:")
for name, value in report["counts"].items():
    print(f"{name:36s} {value}")
```

Important counters include `hierarchical_nodes`, `knn_graph_builds`,
`null_realizations`, `internal_stability_runs`, `leiden_calls`,
`global_membership_runs`, and the number of process or thread workers used.

`hierarchical_tree` is an inclusive wall-time measurement. Other node-level
timings describe work within that stage. Under process-based membership,
worker stage timings are summed across workers and therefore represent
cumulative worker elapsed time, not wall time; they can exceed
`global_membership_stability`.

Disable profiling with `advanced={"profile": False}` when collecting final
production timings. Profiling does not alter the random stream or algorithm.

## Exact optimizations in this development build

- **Cached TwoNN:** the first two distances from the exact kNN query are reused
  for intrinsic-dimension estimation. If zero-distance duplicates are present,
  the legacy TwoNN query is used to preserve its duplicate handling.
- **Lazy density order:** the stable density sort is only calculated when a
  caller requests `graph.order`; the estimator does not pay for an unused sort.
- **Vectorized membership matching:** basin overlap counts use integer labels
  and `bincount`, retaining the original overlap denominator and first-maximum
  tie rule.
- **Process-isolated global membership:** when Leiden is active and available,
  independent membership trees can run in separate spawned processes. Samples
  and seeds are created in the parent process, and results are reduced in the
  same order. A shared-memory input array avoids copying the full catalogue
  into each worker.
- **Stage instrumentation:** exposes where the fit spends time and how many
  node, null, stability, graph, and Leiden operations are executed.

## Exact shared spatial-index experiment

`advanced={"shared_spatial_index": True}` enables an exact candidate-expansion
query against one global cKDTree. It filters candidates to the requested subset,
expands the query until enough subset neighbours are found, and falls back to
a local cKDTree for boundary ties or unfavourable subsets. This is retained for
experimentation only. In the local benchmark `N=10,000`, `D=5`, subset fraction
`0.8`, `K=21`, its median was about `0.303 s` versus `0.077 s` for rebuilding
a local exact cKDTree. Therefore the option is disabled by default. Benchmark
your own distribution before enabling it.

## What is intentionally unchanged

- Graph-scale family and adaptive-K selection.
- Poisson/permutation null models, `P`, significance and family correction.
- Internal stability budget `B` and global membership budget `pi_runs`.
- H0 filtration, multi-K MSF, selected full graph and merge-tree.
- Leiden CPM objective, gamma candidates and acceptance rule.
- Halo filtering, rescue and optional tail-candidate rules.

## Process-based membership notes

The process path is used only if `membership_processes=True`, Leiden is enabled
and importable, more than one worker fits the configured memory budget, and
there are multiple global membership runs. Each worker has an independent
Python process and local RNG seed. Inner `n_jobs` is set to one to avoid nested
parallel oversubscription. Process startup has overhead, so small datasets may
not benefit. The current process smoke test validates shared-memory transport
and deterministic task ordering, but a full multi-process Leiden benchmark
should be run in the target Colab environment.

## Scaling interpretation

For fixed low dimension and fixed neighbour/scale budgets, exact cKDTree
queries often behave close to `O(n log n)` on favourable distributions, but
their worst case can approach quadratic time. Recursive hierarchy, Monte Carlo
replication, and Leiden remain data-dependent. This build does not claim a
worst-case `O(N log N)` bound for the complete ENTRAP fit.

## Colab-oriented configuration

For a Colab runtime with a working `igraph`/`leidenalg` installation, start with
an explicit worker cap and inspect the returned profile before changing any
statistical budget:

```python
model = ENTRAP(
    min_cluster_size=15,
    significance=0.05,
    advanced={
        "seed": 42,
        "P": 199,
        "stability_B": 50,
        "pi_runs": 50,
        "pi_full_stability": True,
        "n_jobs": -1,
        "parallel_max_workers": 4,
        "parallel_memory_mb": 2048,
        "membership_processes": True,
        "shared_spatial_index": False,
        "profile": True,
    },
)
model.fit(X)
print(model.profile_report_)
```

This is an execution configuration, not a recommendation to reduce the
scientific Monte Carlo budgets. The worker cap is only an initial setting;
Colab RAM and CPU availability vary by runtime. On platforms where spawned
processes cannot be created from the notebook environment, set
`membership_processes=False` and use the profiler to understand the resulting
serial/inner-thread execution path.


## Rust edge-null acceleration

For mutual-reachability edge filtration, ENTRAP can evaluate repeated
block-permutation H0 sweeps through the Rust extension. NumPy generates the
permutations to preserve the existing sampling sequence. The Rust kernel
reuses per-worker scratch buffers and parallelizes independent permutations.
The Python wrapper limits both worker count and permutation-batch memory.

Build the extension using `COLAB_SETUP.md`, then run
`python benchmarks/benchmark_rust_null.py`. Compare the measured threshold and
runtime against the Cython path on the same machine. Do not extrapolate a speedup
from a small synthetic graph to a Gaia-scale dataset without measuring it.
