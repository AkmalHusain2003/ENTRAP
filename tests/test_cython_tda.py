import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree

from entrap.tda import (
    compute_h0_diagram,
    compute_persistence_entropy,
    compute_sequential_persistence_entropy,
)
from entrap._tda_distance import supports_metric


def reference_mst_deaths(points, metric="euclidean"):
    distances = cdist(points, points, metric=metric)
    distances = distances.astype(np.float32).astype(np.float64)
    np.fill_diagonal(distances, 0.0)
    tree = minimum_spanning_tree(distances)
    return np.sort(np.asarray(tree.data, dtype=np.float64))


def entropy_from_deaths(deaths):
    values = np.asarray(deaths, dtype=np.float64)
    values = values[values > 1e-12]
    if values.size == 0:
        return 0.0
    probabilities = values / values.sum()
    return float(-np.sum(probabilities * np.log(probabilities + 1e-12)))


def test_h0_deaths_match_independent_mst_reference():
    rng = np.random.default_rng(314159)
    points = rng.normal(size=(48, 4))
    diagram = compute_h0_diagram(points, metric="euclidean")
    deaths = np.sort(diagram[:, 1][diagram[:, 1] > 1e-12])
    expected = reference_mst_deaths(points)
    np.testing.assert_allclose(deaths, expected, rtol=2e-7, atol=1e-8)


def test_incremental_entropy_matches_recomputed_mst():
    rng = np.random.default_rng(271828)
    points = rng.normal(size=(75, 3))
    initial = np.ascontiguousarray(points[:24])
    indices = np.array([31, 25, 62, 24, 71, 49, 53, 30], dtype=np.int64)

    actual, returned_indices = compute_sequential_persistence_entropy(
        initial,
        np.ascontiguousarray(points),
        indices,
        metric="euclidean",
        candidates_are_indices=True,
    )
    assert returned_indices is indices

    expected = []
    for end in range(1, indices.size + 1):
        active = np.vstack((initial, points[indices[:end]]))
        expected.append(entropy_from_deaths(reference_mst_deaths(active)))

    np.testing.assert_allclose(actual, expected, rtol=2e-7, atol=1e-8)


def test_supported_metrics_match_independent_mst_reference():
    rng = np.random.default_rng(161803)
    cases = {
        "euclidean": rng.normal(size=(32, 5)),
        "cityblock": rng.normal(size=(32, 5)),
        "chebyshev": rng.normal(size=(32, 5)),
        "cosine": rng.normal(size=(32, 5)),
        "correlation": rng.normal(size=(32, 5)),
        "sqeuclidean": rng.normal(size=(32, 5)),
        "canberra": rng.uniform(0.1, 2.0, size=(32, 5)),
        "braycurtis": rng.uniform(0.1, 2.0, size=(32, 5)),
        "hamming": rng.integers(0, 2, size=(32, 12)).astype(np.float64),
        "jaccard": rng.integers(0, 2, size=(32, 12)).astype(np.float64),
    }

    for metric, points in cases.items():
        assert supports_metric(metric)
        diagram = compute_h0_diagram(points, metric=metric)
        actual = np.sort(diagram[:, 1][diagram[:, 1] > 1e-12])
        expected = reference_mst_deaths(points, metric=metric)
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=2e-7,
            atol=1e-8,
            err_msg=f"H0 death values differ for metric={metric}",
        )


def test_alias_metrics_are_supported():
    for metric in ("l2", "minkowski", "manhattan", "l1"):
        assert supports_metric(metric)


def test_unsupported_metric_is_rejected():
    assert not supports_metric("not-a-real-metric")
    with pytest.raises(ValueError, match="not supported"):
        compute_h0_diagram(np.ones((3, 2)), metric="not-a-real-metric")


def test_empty_and_single_point_diagrams_are_well_formed():
    assert compute_h0_diagram(np.empty((0, 2))).shape == (1, 2)
    assert compute_h0_diagram(np.array([[1.0, 2.0]])).shape == (1, 2)
    assert compute_persistence_entropy(np.zeros((1, 2))) == 0.0


def test_duplicate_points_do_not_change_entropy_with_zero_edges():
    points = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    diagram = compute_h0_diagram(points)
    assert np.all(np.isfinite(diagram))
    assert np.all(diagram[:, 1] >= 0.0)
    # The MST contains one zero-length edge plus two unit edges. SciPy's
    # sparse MST storage omits explicit zero entries, so use the exact
    # mathematical death multiset for this duplicate-point edge case.
    assert compute_persistence_entropy(diagram) == pytest.approx(np.log(2.0))


def test_empty_candidate_sequence_returns_empty_entropy():
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    values, indices = compute_sequential_persistence_entropy(
        points,
        points,
        np.array([], dtype=np.int64),
        candidates_are_indices=True,
    )
    assert values.shape == (0,)
    assert indices.size == 0


def test_invalid_candidate_index_is_rejected():
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    with pytest.raises(IndexError):
        compute_sequential_persistence_entropy(
            points,
            points,
            np.array([5], dtype=np.int64),
            candidates_are_indices=True,
        )
