# ENTRAP — Cython implementation

ENTRAP (**EN**tropy-based **T**opological **R**escue of **A**mbiguous **P**oints) refines HDBSCAN results by evaluating ambiguous noise points with persistence entropy.

This distribution uses Cython for the ENTRAP numerical components and for the H0 persistence engine. It has no Rust toolchain dependency and no Ripser runtime dependency.

## 1. Install

Once a compatible binary wheel is published, install ENTRAP with:

```bash
python -m pip install --upgrade entrap
```

For Google Colab:

```python
!pip install --upgrade entrap
```

A compatible precompiled wheel includes the Cython extensions. Users installing a wheel do not need Cython or a C/C++ compiler.

Until the first PyPI release is published, install from GitHub by building the Cython extensions locally:

```bash
python -m pip install git+https://github.com/AkmalHusain2003/ENTRAP.git
```

A source installation requires Python development headers and a platform C compiler. On Windows, use Microsoft C++ Build Tools and Developer PowerShell. On Google Colab, the source build can be prepared with:

```python
!apt-get update -qq
!apt-get install -y -qq build-essential
!pip install --upgrade pip
!pip install --no-cache-dir git+https://github.com/AkmalHusain2003/ENTRAP.git
```

There is no Rust installation step.

## 2. Supported build targets

| Platform | Wheel target | Python versions |
|---|---|---|
| Linux x86-64 | manylinux x86-64 | CPython 3.9–3.13 |
| Windows x64 | win_amd64 | CPython 3.9–3.13 |
| macOS Intel | macOS x86-64 | CPython 3.9–3.13 |
| macOS Apple Silicon | macOS arm64 | CPython 3.9–3.13 |

The GitHub Actions workflow uses cibuildwheel to compile and test the extensions on each target. Wheels are platform- and Python-ABI-specific.

## 3. Build from source

Requirements:

- Python 3.9–3.13.
- NumPy, SciPy, scikit-learn, HDBSCAN, Joblib, Matplotlib, and Kneed.
- Cython 3 or newer.
- A platform C compiler (MSVC on Windows, GCC/Clang on Linux/macOS).

From the project root:

```bash
python -m pip install --upgrade pip build
python -m build --wheel
```

On Windows PowerShell, clean previous outputs before rebuilding:

```powershell
Remove-Item -Recurse -Force .\build, .\dist, .\entrap.egg-info -ErrorAction SilentlyContinue
python -m build --wheel --verbose
```

Cython-generated C sources are written under `build/cython/`, not beside the `.pyx` sources. The wheel contains the compiled extensions for the target platform.

## 4. Cython H0 persistence engine

ENTRAP requires finite zero-dimensional persistence intervals (H0). For a finite metric space with a Vietoris–Rips filtration, the finite H0 death times are the edge weights of a minimum spanning tree (MST).

The Cython H0 engine is divided into focused modules:

| Module | Responsibility |
|---|---|
| `entrap/_tda_distance.pyx` | Metric normalization, validation, and pairwise point distances |
| `entrap/_tda_mst.pyx` | Initial MST construction using Prim's algorithm |
| `entrap/_tda_dynamic.pyx` | Incremental MST updates using a Link-Cut Tree |
| `entrap/_tda_entropy.pyx` | Persistence entropy from current MST edge weights |
| `entrap/tda.pyx` | Public interface used by the ENTRAP clustering engine |

The computation proceeds as follows:

1. Build the initial cluster MST using Prim's algorithm.
2. Insert candidate points in the existing ENTRAP Mahalanobis order.
3. Add each new point's edges to earlier points and update the MST. If an inserted edge is shorter than the maximum edge on the corresponding tree path, replace that maximum edge.
4. Compute persistence entropy from the current MST edge weights after each candidate insertion.

The Link-Cut Tree maintains connectivity and path-maximum queries without reconstructing the whole MST at every insertion. The initial MST construction is quadratic in the initial cluster size; candidate point updates use dynamic tree operations and entropy scans.

The Cython H0 engine supports:

```text
euclidean, l2, minkowski (p=2), sqeuclidean,
cityblock, manhattan, l1, chebyshev, cosine, correlation,
hamming, jaccard, canberra, braycurtis
```

Metrics such as `mahalanobis` and `seuclidean` are not supported by this H0 engine. Minkowski is implemented with `p=2`; custom metric parameters are rejected rather than silently changing the metric definition.

Edge weights are quantized to `float32` before being used in the MST to preserve the established numerical convention. Persistence entropy retains the ENTRAP lifetime threshold and probability adjustment of `1e-12`.

## 5. Validation and benchmark

Run the tests after building or installing the package:

```bash
python -m pytest tests -q
```

The tests compare the Cython H0 deaths and sequential entropy values against independent SciPy MST calculations for supported metrics and candidate insertions.

Run the component benchmark from the project root:

```bash
python benchmarks/benchmark_cython_tda.py --cluster-size 250 --candidate-count 100 --features 3 --repeats 5
```

This benchmark compares the incremental Cython implementation with repeated full MST reconstruction using SciPy. It is a component-level benchmark, not an end-to-end ENTRAP runtime claim. Compare both implementations on identical data and hardware.

## 6. Basic usage

```python
import numpy as np
from entrap import ENTRAP

rng = np.random.default_rng(42)
X = rng.normal(size=(500, 2))

model = ENTRAP(min_cluster_size=30, metric="euclidean")
labels = model.fit_predict(X)  # -1 denotes noise
print(model.get_summary())
```

The main parameters are:

| Parameter | Default | Description |
|---|---:|---|
| `min_cluster_size` | `30` | Passed to HDBSCAN. |
| `min_samples` | `None` | Passed to HDBSCAN; ENTRAP retains its existing default when omitted. |
| `ridge_epsilon` | `1e-6` | Covariance regularization used by the numerical core. |
| `metric` | `"euclidean"` | Distance metric used by HDBSCAN and the Cython H0 engine. |
| `metric_params` | `None` | Not supported except `p=2` for Minkowski. |
| `use_memmap` | `True` | Controls the existing bounded-memory TWENN path. |
| `enable_tracking` | `False` | Enables diagnostic tracking and plotting data. |
| `n_jobs` | `-1` | Requested parallel worker count; `-1` uses all available workers. |
| `max_n_jobs` | `None` | Optional cap on the effective worker count. |

## 7. Algorithm preservation

The replacement changes the implementation language of the H0 computational backend, not the ENTRAP clustering algorithm. HDBSCAN initialization, TWENN/DEK, candidate identification, Mahalanobis candidate ordering, entropy-based evaluation, Kneedle thresholding, conflict resolution, and final point assignment remain in their existing modules.

The Cython implementation is ENTRAP-specific and computes H0 only; it is not a general-purpose replacement for all dimensions of Ripser.

## 8. Scientific reference

The H0/MST relationship and computational context are informed by:

Bauer, U. (2021). *Ripser: efficient computation of Vietoris–Rips persistence barcodes*. Journal of Applied and Computational Topology, 5, 391–423. [https://doi.org/10.1007/s41468-021-00071-5](https://doi.org/10.1007/s41468-021-00071-5).

The implementation in this package is an ENTRAP-specific Cython implementation. Ripser is a scientific reference, not an installed runtime dependency.

## 9. License

ENTRAP is distributed under the MIT License. See `LICENSE`.
