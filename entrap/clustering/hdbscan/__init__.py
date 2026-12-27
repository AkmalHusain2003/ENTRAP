"""Cython HDBSCAN* implementation used by ENTRAP.

Method references: Campello et al. (2013, 2015); McInnes et al. (2017).
Full citations are listed in the project README.
"""

import numpy as np

from .core_distance import compute_core_distances
from .mst import compute_mutual_reachability_mst
from .hierarchy import build_single_linkage
from .condensed_tree import condense_single_linkage
from .stability import compute_stability
from .selection import select_eom_clusters
from .labeling import assign_labels_and_probabilities


def fit_hdbscan(X, min_cluster_size=30, min_samples=None, metric="euclidean",
                alpha=1.0, return_details=False):
    """Fit the default HDBSCAN* workflow used by ENTRAP.

    This implementation currently supports the parameter subset used by the
    original ENTRAP estimator: EOM selection, alpha=1 by default, no single
    cluster selection, and the contrib-HDBSCAN min_samples convention.
    """
    points = np.ascontiguousarray(X, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D feature matrix")
    if not np.all(np.isfinite(points)):
        raise ValueError("X contains NaN or infinite values")
    if int(min_cluster_size) < 2:
        raise ValueError("min_cluster_size must be at least 2")

    effective_min_samples = int(min_cluster_size if min_samples is None else min_samples)
    if effective_min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    if points.shape[0] <= effective_min_samples:
        raise ValueError("min_samples must be smaller than the number of samples")

    core = compute_core_distances(points, effective_min_samples, metric)
    mst = compute_mutual_reachability_mst(points, core, metric, alpha)
    linkage = build_single_linkage(mst, points.shape[0])
    condensed = condense_single_linkage(linkage, int(min_cluster_size))
    stability, deaths = compute_stability(condensed)
    selected = select_eom_clusters(condensed, stability)
    labels, probabilities = assign_labels_and_probabilities(condensed, selected, deaths)

    if return_details:
        return labels, probabilities, {
            "core_distances": core,
            "mst_edges": mst,
            "single_linkage_tree": linkage,
            "condensed_tree": condensed,
            "stability": stability,
            "selected_clusters": selected,
        }
    return labels, probabilities


__all__ = [
    "fit_hdbscan",
    "compute_core_distances",
    "compute_mutual_reachability_mst",
    "build_single_linkage",
    "condense_single_linkage",
    "compute_stability",
    "select_eom_clusters",
    "assign_labels_and_probabilities",
]
