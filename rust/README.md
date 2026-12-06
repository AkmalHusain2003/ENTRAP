# Optional Rust backend

The Rust extension is an experimental, opt-in implementation of the exact shared-edge
multi-K H0 summary kernel. It does not replace the selected full graph, merge tree,
Leiden CPM graph, null model, or recursive hierarchy.

Build from this directory with:

```bash
python -m pip install maturin
maturin develop --manifest-path Cargo.toml
```

Run parity tests with:

```bash
python -m pytest tests/test_rust_msf.py -q
```

The Rust backend is never selected implicitly. Set `ENTRAP_BACKEND=rust` to request it.
If the extension is absent, the existing Cython implementation remains active. Inputs
with non-finite coordinates or density values also use the established Cython path.

The Rust kernel releases the Python GIL during computation. It currently uses a
single-threaded deterministic edge sort and Union-Find sweep. Rayon is deliberately
not enabled until a benchmark demonstrates a safe benefit without oversubscription.
