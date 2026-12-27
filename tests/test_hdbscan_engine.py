import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


def sklearn_hdbscan_class():
    cluster_module = pytest.importorskip("sklearn.cluster")
    estimator = getattr(cluster_module, "HDBSCAN", None)
    if estimator is None:
        pytest.skip("This scikit-learn version does not provide HDBSCAN")
    return estimator

from entrap.clustering.hdbscan import (
    compute_core_distances,
    compute_mutual_reachability_mst,
    build_single_linkage,
    condense_single_linkage,
    compute_stability,
    select_eom_clusters,
    fit_hdbscan,
)


def test_core_distances_match_pairwise_reference():
    rng = np.random.default_rng(20261227)
    X = rng.normal(size=(64, 4))
    min_samples = 9
    actual = compute_core_distances(X, min_samples, metric="euclidean")
    distances = cdist(X, X, metric="euclidean")
    expected = np.partition(distances, min_samples, axis=1)[:, min_samples]
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-13)


def test_mutual_reachability_mst_matches_scipy_edge_weights():
    rng = np.random.default_rng(314159)
    X = rng.normal(size=(52, 3))
    core = compute_core_distances(X, 7, metric="euclidean")
    actual = compute_mutual_reachability_mst(X, core, metric="euclidean")

    distances = cdist(X, X, metric="euclidean")
    mutual = np.maximum(np.maximum(distances, core[:, None]), core[None, :])
    np.fill_diagonal(mutual, 0.0)
    reference = minimum_spanning_tree(mutual)

    np.testing.assert_allclose(
        np.sort(actual[:, 2]),
        np.sort(reference.data),
        rtol=1e-12,
        atol=1e-12,
    )


def test_single_linkage_tree_is_valid_and_monotone():
    rng = np.random.default_rng(271828)
    X = rng.normal(size=(40, 3))
    core = compute_core_distances(X, 5)
    mst = compute_mutual_reachability_mst(X, core)
    linkage = build_single_linkage(mst, len(X))

    assert linkage.shape == (len(X) - 1, 4)
    assert np.all(np.diff(linkage[:, 2]) >= -1e-14)
    np.testing.assert_array_equal(linkage[-1, 3], len(X))


def test_condensed_tree_and_stability_are_finite_for_nonduplicate_data():
    rng = np.random.default_rng(161803)
    X = rng.normal(size=(80, 3))
    core = compute_core_distances(X, 8)
    mst = compute_mutual_reachability_mst(X, core)
    linkage = build_single_linkage(mst, len(X))
    condensed = condense_single_linkage(linkage, 10)
    stability, deaths = compute_stability(condensed)

    assert condensed.dtype.names == ("parent", "child", "lambda_val", "child_size")
    assert condensed.size > 0
    assert np.all(condensed["child_size"] >= 1)
    assert np.all(np.isfinite(condensed["lambda_val"]) | np.isinf(condensed["lambda_val"]))
    assert stability
    assert deaths.ndim == 1
    assert select_eom_clusters(condensed, stability).issubset(set(stability))


def test_native_hdbscan_matches_sklearn_reference_on_stable_blob_data():
    reference_class = sklearn_hdbscan_class()

    # The previous ENTRAP configuration counts min_samples excluding the query point.
    # scikit-learn's implementation
    # counts the point itself, hence the reference value is incremented by one.
    for seed in range(8):
        X, _ = make_blobs(
            n_samples=180,
            centers=4,
            n_features=4,
            cluster_std=[0.35, 0.55, 0.8, 1.0],
            random_state=seed,
        )
        min_cluster_size = 20
        min_samples = 10

        labels, probabilities = fit_hdbscan(
            X,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
        )
        reference = reference_class(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples + 1,
            metric="euclidean",
            algorithm="brute",
            cluster_selection_method="eom",
            allow_single_cluster=False,
            copy=True,
        ).fit(X)

        assert adjusted_rand_score(labels, reference.labels_) == pytest.approx(1.0)
        np.testing.assert_array_equal(labels == -1, reference.labels_ == -1)
        np.testing.assert_allclose(probabilities, reference.probabilities_, rtol=1e-10, atol=1e-10)



def test_native_hdbscan_matches_reference_on_randomized_tie_sensitive_cases():
    reference_class = sklearn_hdbscan_class()

    for seed in range(30):
        X, _ = make_blobs(
            n_samples=240,
            centers=4,
            n_features=4,
            cluster_std=[0.25, 0.45, 0.7, 1.0],
            random_state=seed,
        )
        if seed % 3 == 0:
            rng = np.random.default_rng(seed + 2000)
            X = np.vstack([X, rng.uniform(-8.0, 8.0, size=(12, 4))])

        min_cluster_size = (10, 15, 20)[seed % 3]
        min_samples = (5, 8, 10)[seed % 3]
        labels, probabilities = fit_hdbscan(
            X,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
        )
        reference = reference_class(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples + 1,
            metric="euclidean",
            algorithm="brute",
            cluster_selection_method="eom",
            allow_single_cluster=False,
            copy=True,
        ).fit(X)

        assert adjusted_rand_score(labels, reference.labels_) == pytest.approx(1.0)
        np.testing.assert_array_equal(labels == -1, reference.labels_ == -1)
        np.testing.assert_allclose(
            probabilities, reference.probabilities_, rtol=1e-10, atol=1e-10
        )


def test_duplicate_points_match_reference_and_keep_finite_probabilities():
    reference_class = sklearn_hdbscan_class()
    X = np.vstack([
        np.zeros((12, 2)),
        np.ones((12, 2)),
        np.full((12, 2), 3.0),
    ])

    labels, probabilities = fit_hdbscan(X, min_cluster_size=5, min_samples=4)
    reference = reference_class(
        min_cluster_size=5,
        min_samples=5,
        metric="euclidean",
        algorithm="brute",
        cluster_selection_method="eom",
        allow_single_cluster=False,
        copy=True,
    ).fit(X)

    assert adjusted_rand_score(labels, reference.labels_) == pytest.approx(1.0)
    np.testing.assert_array_equal(labels == -1, reference.labels_ == -1)
    np.testing.assert_allclose(
        probabilities, reference.probabilities_, rtol=1e-10, atol=1e-10
    )
    assert np.isfinite(probabilities).all()

def test_native_hdbscan_matches_reference_for_non_euclidean_metrics():
    reference_class = sklearn_hdbscan_class()
    rng = np.random.default_rng(1234)
    X, _ = make_blobs(
        n_samples=160,
        centers=4,
        n_features=3,
        cluster_std=[0.3, 0.45, 0.6, 0.8],
        random_state=4,
    )

    for metric, data in (
        ("manhattan", X),
        ("cosine", X),
        ("canberra", np.abs(X) + 0.1),
    ):
        labels, probabilities = fit_hdbscan(data, 15, 10, metric=metric)
        reference = reference_class(
            min_cluster_size=15,
            min_samples=11,
            metric=metric,
            algorithm="brute",
            cluster_selection_method="eom",
            allow_single_cluster=False,
            copy=True,
        ).fit(data)
        assert adjusted_rand_score(labels, reference.labels_) == pytest.approx(1.0)
        np.testing.assert_array_equal(labels == -1, reference.labels_ == -1)
        np.testing.assert_allclose(probabilities, reference.probabilities_, rtol=1e-10, atol=1e-10)


def test_hdbscan_rejects_invalid_min_samples():
    X = np.arange(30, dtype=np.float64).reshape(15, 2)
    with pytest.raises(ValueError, match="min_samples"):
        fit_hdbscan(X, min_cluster_size=5, min_samples=15)
