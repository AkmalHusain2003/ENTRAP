# Rust backend

The Rust extension is the default backend for the exact shared-edge multi-K H0/MSF
summary kernel. It does not yet replace the full graph, merge tree, Leiden CPM graph,
null model, density estimation, membership inference, or recursive hierarchy. Those
parts still use the existing Python/Cython implementation.

Build from the repository root with:

```bash
python -m pip install maturin
maturin develop --manifest-path rust/Cargo.toml
```

Run parity tests with:

```bash
python -m pytest tests/test_rust_msf.py -q
```

`ENTRAP_BACKEND` defaults to `rust`. If the Rust extension is missing or the inputs
contain non-finite coordinates/density values, ENTRAP raises an error instead of
silently falling back to Cython. To explicitly use the previous implementation for
debugging or comparison, set `ENTRAP_BACKEND=cython`.

The kernel releases the Python GIL during computation. It uses a deterministic,
single-threaded edge sort and Union-Find sweep. Rayon remains deferred until benchmarks
demonstrate a benefit without thread oversubscription.


## Batched edge-filtration null kernel

`edge_null_maxima_batch` evaluates the maximum finite H0 persistence for a
batch of block-permuted density vectors. NumPy continues to generate the
permutations in Python, preserving the existing RNG stream and null-model
sampling rule. Rust performs the edge-level calculation, stable event ordering,
and union-find sweep, parallelized across permutations with a bounded worker
count supplied by the Python caller.
