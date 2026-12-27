# ENTRAP

**EN**tropy-based **T**opological **R**escue of **A**mbiguous **P**oints is a density-based clustering refinement method. ENTRAP evaluates ambiguous noise points using persistence entropy while preserving its HDBSCAN*-based initialization and existing TWENN/DEK refinement workflow.

This release implements the HDBSCAN* initialization and H0 persistence engine in Cython. It does not require the external `hdbscan`, Ripser, or Rust packages.

## Installation

Install a compatible published wheel:

```bash
python -m pip install entrap
```

Google Colab:

```python
!pip install entrap
```

A compatible binary wheel includes the compiled extensions; users do not need Cython or a native compiler.

Until a wheel is published for your platform and Python version, install from source:

```bash
python -m pip install git+https://github.com/AkmalHusain2003/ENTRAP.git
```

Source builds require Python 3.9–3.13, Cython 3+, NumPy, and a platform C compiler (MSVC on Windows; GCC or Clang on Linux/macOS). Google Colab source-build preparation:

```python
!apt-get update -qq
!apt-get install -y -qq build-essential
!pip install --upgrade pip
!pip install git+https://github.com/AkmalHusain2003/ENTRAP.git
```

## Project layout

Implementation files are grouped by their role. Algorithm-specific references are recorded in the relevant source files and listed in the scientific references section below.

```text
entrap/
├── __init__.py                 # Public package API
├── estimator.pyx               # ENTRAP estimator
├── core/
│   ├── constants.py             # Shared numerical settings
│   ├── kernels.pyx              # Numerical kernels
│   ├── utils.pyx                # Validation and shared helpers
│   └── memory.pyx               # Memory and temporary-file management
├── clustering/
│   └── hdbscan/
│       ├── core_distance.pyx
│       ├── mutual_reachability.pyx
│       ├── mst.pyx
│       ├── hierarchy.pyx
│       ├── condensed_tree.pyx
│       ├── stability.pyx
│       └── selection.pyx / labeling.pyx
├── estimation/
│   ├── intrinsic_dimension.pyx  # TWO-NN/TWENN estimate
│   └── density_equalization.pyx # ENTRAP DEK component
├── tda/
│   ├── distance.pyx             # Metric kernels
│   ├── mst.pyx                  # Initial H0 MST
│   ├── dynamic.pyx              # Incremental MST / Link-Cut Tree
│   ├── entropy.pyx              # Persistence entropy kernel
│   └── api.pyx                  # H0 and entropy interface
└── pipeline/
    ├── engine.pyx               # ENTRAP refinement orchestration
    ├── results.pyx              # Result container
    └── tracker.pyx              # Optional diagnostics
```

## Build from source

Install build requirements and build a wheel:

```bash
python -m pip install --upgrade pip build
python -m build --wheel
```

On Windows, use Developer PowerShell for Visual Studio so MSVC is available. To rebuild cleanly in PowerShell:

```powershell
Remove-Item -Recurse -Force .\build, .\dist, .\entrap.egg-info -ErrorAction SilentlyContinue
python -m build --wheel --verbose
```

Cython-generated C files are written under `build/cython/`; they are not maintained beside the `.pyx` sources. The wheel contains platform-specific native extensions.

## Native HDBSCAN* implementation

The internal Cython engine implements the HDBSCAN* stages used by ENTRAP: core distances, mutual-reachability weights, an exact Prim minimum spanning tree, single-linkage hierarchy, condensed tree, cluster stability, Excess of Mass (EOM) selection, and membership assignment.

The supported configuration matches ENTRAP's established use: `alpha=1.0`, `cluster_selection_method="eom"`, `allow_single_cluster=False`, zero cluster-selection epsilon, and `min_samples` defaulting to `min_cluster_size`. The contrib-HDBSCAN convention for `min_samples` (excluding the query point) is retained. Unsupported HDBSCAN options are rejected rather than silently ignored.

The MST is computed over the complete mutual-reachability graph. This avoids approximate-neighbor graph shortcuts and uses O(n) auxiliary MST memory, at the cost of O(n²) distance evaluations. Equal-weight edges are handled deterministically. Valid MSTs can differ on tied data; for that reason, parity tests use the exact/brute reference path where available.

The implementation is an independent Cython implementation of the published HDBSCAN* method. It does not import, vendor, or require the external `hdbscan` package. The published method is cited below for scientific attribution.

## H0 persistence engine

ENTRAP uses finite zero-dimensional persistence intervals (H0). For a finite metric space with a Vietoris–Rips filtration, the finite H0 death times are the edge weights of a minimum spanning tree.

The Cython engine builds the initial MST using Prim's algorithm. It then inserts candidates in ENTRAP's existing Mahalanobis order and updates the tree using a Link-Cut Tree. Persistence entropy is evaluated from the current MST edge weights after each insertion. This is an ENTRAP-specific H0 implementation, not a general replacement for all dimensions of Ripser.

Supported metrics are `euclidean`, `l2`, `minkowski` (p=2), `sqeuclidean`, `cityblock`, `manhattan`, `l1`, `chebyshev`, `cosine`, `correlation`, `hamming`, `jaccard`, `canberra`, and `braycurtis`. Unsupported metrics and parameters are rejected.

## Validation

Build the package before running tests:

```bash
python -m build --wheel
python -m pip install --force-reinstall dist/entrap-*.whl
python -m pytest tests -q
```

The test suite compares H0 death times and sequential entropy with independent MST calculations. The internal HDBSCAN* stages are checked against independent pairwise/MST calculations and scikit-learn's exact/brute HDBSCAN implementation when available. No test imports the external `hdbscan` distribution.

The H0 benchmark is a component benchmark, not an end-to-end ENTRAP runtime claim:

```bash
python benchmarks/benchmark_cython_tda.py --cluster-size 250 --candidate-count 100 --features 3 --repeats 5
```

## Usage

```python
import numpy as np
from entrap import ENTRAP

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 2))

model = ENTRAP(min_cluster_size=30, metric="euclidean")
labels = model.fit_predict(X)  # -1 denotes noise
print(model.get_summary())
```

## Scientific references

| Source files | Method or implementation context | References |
|---|---|---|
| `clustering/hdbscan/` | HDBSCAN* hierarchy, stability, and EOM selection | [1–3] |
| `estimation/intrinsic_dimension.pyx`, `core/kernels.pyx` | TWO-NN/TWENN intrinsic-dimension estimator | [4] |
| `tda/mst.pyx`, `tda/dynamic.pyx` | H0/MST computation and dynamic-tree operations | [6, 8] |
| `tda/entropy.pyx`, `core/kernels.pyx` | Persistence entropy | [7] |
| `estimation/density_equalization.pyx` | ENTRAP-specific DEK method; no external implementation is bundled | — |
| `core/`, `pipeline/` | Supporting numerical and software infrastructure | See method-specific sources above |

**HDBSCAN* and cluster stability**

1. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *PAKDD 2013*, 160–172. [https://doi.org/10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14).
2. Campello, R. J. G. B., Moulavi, D., Zimek, A., & Sander, J. (2015). Hierarchical density estimates for data clustering, visualization, and outlier detection. *ACM Transactions on Knowledge Discovery from Data*, 10(1), 5:1–5:51. [https://doi.org/10.1145/2733381](https://doi.org/10.1145/2733381).
3. McInnes, L., Healy, J., & Astels, S. (2017). hdbscan: Hierarchical density based clustering. *Journal of Open Source Software*, 2(11), 205. [https://doi.org/10.21105/joss.00205](https://doi.org/10.21105/joss.00205).

**Intrinsic dimension and density equalization**

4. Facco, E., d'Errico, M., Rodriguez, A., & Laio, A. (2017). Estimating the intrinsic dimension of datasets by a minimal neighborhood information. *Scientific Reports*, 7, 12140. [https://doi.org/10.1038/s41598-017-11873-y](https://doi.org/10.1038/s41598-017-11873-y).
5. Density Equalization K (DEK) is an ENTRAP-specific component. Its implementation is original to this project; no third-party implementation is bundled.

**Persistent homology and data structures**

6. Bauer, U. (2021). Ripser: efficient computation of Vietoris–Rips persistence barcodes. *Journal of Applied and Computational Topology*, 5, 391–423. [https://doi.org/10.1007/s41468-021-00071-5](https://doi.org/10.1007/s41468-021-00071-5).
7. Chintakunta, H., Gentimis, T., González-Díaz, R., Jiménez, M.-J., & Krim, H. (2015). An entropy-based persistence barcode. *Pattern Recognition*, 48(2), 391–401. [https://doi.org/10.1016/j.patcog.2014.06.023](https://doi.org/10.1016/j.patcog.2014.06.023).
8. Sleator, D. D., & Tarjan, R. E. (1983). A data structure for dynamic trees. *Journal of Computer and System Sciences*, 26(3), 362–391. [https://doi.org/10.1016/0022-0000(83)90006-5](https://doi.org/10.1016/0022-0000(83)90006-5).

## License

ENTRAP is distributed under the MIT License. See `LICENSE`.
