# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# ENTRAP refinement orchestration; method references are listed in README.md.

import numpy as np
cimport numpy as cnp
import multiprocessing
from joblib import Parallel, delayed

from entrap.core.constants import RIDGE_EPSILON, K_MIN
from entrap.core.utils import validate_metric, validate_metric_params, optimize_memory
from entrap.core.kernels import (
    compute_cluster_mean,
    compute_cluster_covariance,
    compute_mahalanobis_sq,
)
from entrap.tda import (
    compute_h0_diagram,
    compute_persistence_entropy,
    compute_sequential_persistence_entropy,
    detect_knee_with_kneed,
)
from entrap.pipeline.tracker import EntropyProgressTracker
from entrap.estimation.density_equalization import Density_Equalization_K

cnp.import_array()


def _evaluate_cluster_worker(cnp.ndarray X,
                              cnp.ndarray labels,
                              int cid,
                              set candidates_set,
                              double ridge_epsilon,
                              str metric,
                              bint enable_tracking=False,
                              bint use_memmap=True):
    cdef int i, idx, d, cluster_size_initial
    cdef double mahal_sq, dist_val, entropy_initial, entropy_after, entropy_before
    cdef double delta_entropy, log_det_Sigma
    cdef bint accepted

    if len(candidates_set) == 0:
        return {}, None

    candidates_list = [idx for idx in candidates_set if labels[idx] == -1]
    if len(candidates_list) == 0:
        return {}, None

    cluster_mask = labels == cid
    cluster_points = X[cluster_mask]
    cluster_size_initial = len(cluster_points)
    d = cluster_points.shape[1]

    entropy_initial = compute_persistence_entropy(
        compute_h0_diagram(cluster_points, metric=metric)
    )

    mu = compute_cluster_mean(np.ascontiguousarray(cluster_points, dtype=np.float64))
    Sigma_reg = compute_cluster_covariance(
        np.ascontiguousarray(cluster_points, dtype=np.float64),
        np.ascontiguousarray(mu, dtype=np.float64),
        ridge_epsilon,
    )

    try:
        Sigma_inv = np.linalg.inv(Sigma_reg)
        log_det_Sigma = float(np.linalg.slogdet(Sigma_reg)[1])
    except np.linalg.LinAlgError:
        Sigma_inv = np.eye(d) / (np.trace(Sigma_reg) / d + 1e-6)
        log_det_Sigma = 0.0

    candidate_distances = []
    for idx in candidates_list:
        diff = X[idx] - mu
        mahal_sq = compute_mahalanobis_sq(
            np.ascontiguousarray(diff, dtype=np.float64),
            np.ascontiguousarray(Sigma_inv, dtype=np.float64),
        )
        dist_val = (
            0.5 * mahal_sq
            + 0.5 * log_det_Sigma
            + (d / 2.0) * np.log(2.0 * np.pi)
        )
        candidate_distances.append((idx, dist_val))

    candidate_distances.sort(key=lambda item: item[1])

    sorted_indices = np.array([x[0] for x in candidate_distances], dtype=np.int64)
    sorted_mahalanobis = None
    if enable_tracking:
        sorted_mahalanobis = np.array([x[1] for x in candidate_distances], dtype=np.float64)

    entropy_values, _ = compute_sequential_persistence_entropy(
        cluster_points, X, sorted_indices, metric=metric,
        candidates_are_indices=True, use_memmap=use_memmap
    )

    cutoff_index = detect_knee_with_kneed(
        np.ascontiguousarray(entropy_values, dtype=np.float64)
    )

    cluster_eval = {}
    for i in range(len(candidate_distances)):
        idx = candidate_distances[i][0]
        dist_val = candidate_distances[i][1]
        accepted = (i < cutoff_index)
        entropy_after = float(entropy_values[i]) if i < len(entropy_values) else float('inf')
        entropy_before = entropy_initial if i == 0 else float(entropy_values[i - 1])
        delta_entropy = entropy_after - entropy_before
        cluster_eval[idx] = {
            'mahalanobis_distance': dist_val,
            'persistence_entropy': entropy_after,
            'entropy_before': entropy_before,
            'delta_entropy': delta_entropy,
            'accepted': accepted,
            'order': i,
        }

    tracking_data = None
    if enable_tracking:
        tracking_data = {
            'cluster_id': cid,
            'candidate_indices': sorted_indices,
            'mahalanobis_distances': sorted_mahalanobis,
            'entropy_values': np.asarray(entropy_values, dtype=np.float64),
            'knee_index': cutoff_index,
            'cluster_size_initial': cluster_size_initial,
            'cluster_size_final': cluster_size_initial,
        }

    return cluster_eval, tracking_data


cdef class Geometric_Persistence_Entropy_Engine:
    cdef public double ridge_epsilon
    cdef public object metric
    cdef public dict metric_params
    cdef public bint use_memmap
    cdef public bint enable_tracking
    cdef public object tracker

    def __init__(self,
                 double ridge_epsilon=RIDGE_EPSILON,
                 metric='euclidean',
                 bint use_memmap=True,
                 bint enable_tracking=False,
                 **metric_params):
        self.ridge_epsilon = ridge_epsilon
        self.metric = validate_metric(metric)
        self.metric_params = validate_metric_params(self.metric, metric_params)
        self.use_memmap = use_memmap
        self.enable_tracking = enable_tracking
        self.tracker = EntropyProgressTracker() if enable_tracking else None

    cdef dict _identify_candidates(self,
                                    cnp.ndarray X,
                                    cnp.ndarray labels,
                                    list cluster_ids,
                                    object dek_selector,
                                    int n_jobs=-1):
        from scipy.spatial import cKDTree
        cdef int cid_int, k_adaptive, k_query

        cluster_candidate_sets = {}
        noise_indices = np.where(labels == -1)[0]

        if len(noise_indices) == 0:
            return {cid: set() for cid in cluster_ids}

        noise_points = X[noise_indices]
        noise_tree = cKDTree(noise_points, compact_nodes=True, balanced_tree=True)

        for cid in cluster_ids:
            cid_int = int(cid)
            cluster_mask = labels == cid_int
            cluster_points = X[cluster_mask]

            if dek_selector is not None:
                k_adaptive = dek_selector.get_k_percentile(cid_int)
            else:
                k_adaptive = <int>K_MIN

            k_query = min(k_adaptive, len(cluster_points))
            distances, indices = noise_tree.query(cluster_points, k=k_query, workers=n_jobs)

            if cluster_points.shape[0] == 1:
                distances = distances.reshape(1, -1)
                indices = indices.reshape(1, -1)

            candidate_local = np.unique(indices.ravel())
            candidate_local = candidate_local[candidate_local < len(noise_points)]

            if len(candidate_local) > 0:
                cluster_candidate_sets[cid_int] = set(
                    int(x) for x in noise_indices[candidate_local]
                )
            else:
                cluster_candidate_sets[cid_int] = set()

        return cluster_candidate_sets

    cdef object _count_dense_labels_inplace(self, cnp.ndarray labels):
        """Count compact labels with a guarded in-place shift."""
        cdef long long min_label, max_label
        if (labels.dtype != np.dtype(np.intp)
                or not labels.flags.c_contiguous
                or not labels.flags.writeable):
            return None
        if labels.size == 0:
            return np.zeros(1, dtype=np.intp)

        min_label = int(labels.min())
        max_label = int(labels.max())
        # Avoid a large count array when IDs are sparse or non-compact.
        if (min_label < -1 or max_label >= labels.size
                or max_label > max(4096, labels.size // 8)):
            return None

        labels += 1
        try:
            counts = np.bincount(labels)
        finally:
            labels -= 1
        return counts

    cdef tuple _resolve_conflicts(self,
                                  cnp.ndarray labels,
                                  dict cluster_evaluations):
        cdef int candidate_idx, total_rescued = 0
        cdef object cid, idx, info, delta, previous, winner_info
        refined_labels = labels.copy()
        best_by_candidate = {}

        # The worker's order field is no longer used after acceptance. Reuse
        # it for the winning cluster ID instead of allocating one tuple per
        # candidate. Strict '<' preserves first-wins behavior for ties/NaNs.
        for cid, evals in cluster_evaluations.items():
            for idx, info in evals.items():
                if not info['accepted']:
                    continue
                delta = info['delta_entropy']
                previous_info = best_by_candidate.get(idx)
                if (previous_info is None
                        or delta < previous_info['delta_entropy']):
                    info['order'] = cid
                    best_by_candidate[idx] = info

        for candidate_idx, winner_info in best_by_candidate.items():
            if refined_labels[candidate_idx] == -1:
                refined_labels[candidate_idx] = winner_info['order']
                total_rescued += 1

        return refined_labels, total_rescued

    cdef dict _compute_final_stats(self,
                                    cnp.ndarray labels,
                                    list cluster_ids,
                                    dict cluster_evaluations):
        cdef int cid_int, rescued, count_index, position, final_size
        cluster_stats = {}
        dense_counts = self._count_dense_labels_inplace(labels)
        if dense_counts is None:
            label_values, label_counts = np.unique(labels, return_counts=True)
        else:
            label_values = label_counts = None

        for cid in cluster_ids:
            cid_int = int(cid)
            evals = cluster_evaluations.get(cid_int, {})
            rescued = sum(
                1 for idx, info in evals.items()
                if info['accepted'] and labels[idx] == cid_int
            )
            if dense_counts is not None:
                count_index = cid_int + 1
                final_size = (int(dense_counts[count_index])
                              if 0 <= count_index < len(dense_counts) else 0)
            else:
                position = int(np.searchsorted(label_values, cid_int))
                final_size = (int(label_counts[position])
                              if position < len(label_values)
                              and label_values[position] == cid_int else 0)
            cluster_stats[cid_int] = {
                'rescued': rescued,
                'candidates_evaluated': len(evals),
                'final_size': final_size,
            }
        return cluster_stats

    def reassign_parallel(self,
                          cnp.ndarray X,
                          cnp.ndarray labels,
                          dek_selector=None,
                          int n_jobs=-1):
        cdef int cid_int

        refined_labels = labels.copy()
        if not (refined_labels == -1).any():
            return refined_labels, 0, {}

        dense_counts = self._count_dense_labels_inplace(refined_labels)
        if dense_counts is not None:
            unique_labels = np.flatnonzero(dense_counts[1:])
            cluster_sizes = [
                (int(cid), int(dense_counts[int(cid) + 1]))
                for cid in unique_labels
            ]
        else:
            label_values, label_counts = np.unique(refined_labels, return_counts=True)
            non_noise = label_values >= 0
            unique_labels = label_values[non_noise]
            cluster_counts = label_counts[non_noise]
            cluster_sizes = [
                (int(cid), int(size))
                for cid, size in zip(unique_labels, cluster_counts)
            ]
        if not cluster_sizes:
            return refined_labels, 0, {}

        # Stable descending sort preserves ascending cluster IDs for equal sizes.
        cluster_sizes.sort(key=lambda x: x[1], reverse=True)
        sorted_cluster_ids = [x[0] for x in cluster_sizes]

        cluster_candidate_sets = self._identify_candidates(
            X, refined_labels, sorted_cluster_ids, dek_selector, n_jobs=n_jobs
        )

        if n_jobs == -1:
            n_jobs = multiprocessing.cpu_count()

        results_list = Parallel(
            n_jobs=n_jobs, backend='loky', max_nbytes='1M', mmap_mode='r',
            pre_dispatch='n_jobs', batch_size=1
        )(
            delayed(_evaluate_cluster_worker)(
                X, refined_labels, cid,
                cluster_candidate_sets[cid],
                self.ridge_epsilon, self.metric, self.enable_tracking, self.use_memmap,
            )
            for cid in sorted_cluster_ids
        )

        cluster_evaluations = {}
        tracking_data_list = []
        for cid, (cluster_eval, tracking_data) in zip(sorted_cluster_ids, results_list):
            cluster_evaluations[cid] = cluster_eval
            if tracking_data is not None:
                tracking_data_list.append((cid, tracking_data))
        del results_list

        refined_labels, total_rescued = self._resolve_conflicts(
            refined_labels, cluster_evaluations
        )

        cluster_stats = self._compute_final_stats(
            refined_labels, sorted_cluster_ids, cluster_evaluations
        )

        if self.enable_tracking and self.tracker is not None:
            for cid, td in tracking_data_list:
                td['cluster_size_final'] = cluster_stats[int(cid)]['final_size']
                self.tracker.record_cluster_progress(**td)

        return refined_labels, total_rescued, cluster_stats

    @optimize_memory
    def reassign(self, cnp.ndarray X, cnp.ndarray labels, dek_selector=None):
        return self.reassign_parallel(X, labels, dek_selector, n_jobs=1)
