"""Estimate membership stability through repeated subsampling."""

from __future__ import annotations
import copy
import math
from multiprocessing import get_context, shared_memory
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from .tree import build_tree, extract_clusters
from .parallel import (
    resolve_workers,
    ordered_thread_map,
    ordered_process_map,
)
from .graph import SharedSpatialIndex
from .profiling import ExecutionProfiler
from .leiden import has_leiden


_PI_SHARED_MEMORY = None
_PI_SHARED_ARRAY = None
_PI_SPATIAL_INDEX = None
_PI_CONFIG = None


def _membership_process_initializer(shm_name, shape, dtype_str, config):
    """Attach read-only shared input data and build one spatial index per worker."""
    global _PI_SHARED_MEMORY, _PI_SHARED_ARRAY, _PI_SPATIAL_INDEX, _PI_CONFIG
    _PI_SHARED_MEMORY = shared_memory.SharedMemory(name=shm_name)
    _PI_SHARED_ARRAY = np.ndarray(
        tuple(shape), dtype=np.dtype(dtype_str), buffer=_PI_SHARED_MEMORY.buf
    )
    _PI_SHARED_ARRAY.flags.writeable = False
    _PI_SPATIAL_INDEX = (
        SharedSpatialIndex(_PI_SHARED_ARRAY)
        if config.shared_spatial_index
        else None
    )
    _PI_CONFIG = copy.copy(config)
    _PI_CONFIG.n_jobs = 1
    _PI_CONFIG.parallel_max_workers = 1


def _membership_process_task(task):
    """Build one independent membership tree inside an isolated Leiden process."""
    idx, seed = task
    local_rng = np.random.default_rng(int(seed))
    local_profiler = ExecutionProfiler(enabled=_PI_CONFIG.profile)
    # The per-worker spatial index persists across tasks and its counters are cumulative.
    # Report only this task's increment, otherwise the parent sums running totals.
    stats_before = (
        dict(_PI_SPATIAL_INDEX.stats) if _PI_SPATIAL_INDEX is not None else {}
    )
    root = build_tree(
        None,
        _PI_SHARED_ARRAY,
        idx,
        _PI_CONFIG,
        None,
        local_rng,
        internal_stability=_PI_CONFIG.pi_full_stability,
        spatial_index=_PI_SPATIAL_INDEX,
        profiler=local_profiler,
    )
    _, basins, _ = extract_clusters(
        root, len(_PI_SHARED_ARRAY), halo_noise=_PI_CONFIG.halo_noise
    )
    spatial_stats = (
        {
            name: int(value) - int(stats_before.get(name, 0))
            for name, value in _PI_SPATIAL_INDEX.stats.items()
        }
        if _PI_SPATIAL_INDEX is not None
        else {}
    )
    return idx, basins, spatial_stats, local_profiler.report()



def _best_reference_overlap(sub_basin, reference_membership,
                             sampled_reference_counts, n_basins):
    """Find the maximum ENTRAP basin overlap using integer-label counts."""
    sub_basin = np.asarray(sub_basin, dtype=np.int64)
    labels = reference_membership[sub_basin]
    intersections = np.bincount(labels[labels >= 0], minlength=n_basins)
    denominators = np.minimum(len(sub_basin), sampled_reference_counts)
    overlaps = np.divide(
        intersections,
        denominators,
        out=np.zeros(n_basins, dtype=np.float64),
        where=denominators > 0,
    )
    best_column = int(np.argmax(overlaps))
    return best_column, float(overlaps[best_column]), intersections

def compute_pi(graph, X, ref_labels, ref_basins, cfg, tracker, rng,
              spatial_index=None, profiler=None):
    """Estimate membership stability with shared spatial search and vectorized overlap."""
    N = graph.N
    C = len(ref_basins)
    if C == 0 or not cfg.compute_pi:
        return (ref_labels >= 0).astype(float), np.zeros((N, max(C, 1))), ref_labels

    pi_counts = np.zeros((N, C), dtype=np.float64)
    present = np.zeros(N, dtype=np.float64)
    sample_size = max(2, int(math.floor(cfg.f * N)))
    runs = int(cfg.pi_runs)

    # Map original points to reference basin columns once, avoiding repeated Python sets.
    reference_membership = np.full(N, -1, dtype=np.int32)
    for column, basin in enumerate(ref_basins.values()):
        reference_membership[np.asarray(basin, dtype=np.int64)] = column

    bytes_per_worker = max(
        1,
        32 * sample_size * X.shape[1]
        + 48 * sample_size * cfg.k_resolved
        + 24 * len(graph.edges),
    )
    workers = resolve_workers(
        cfg.n_jobs,
        runs,
        cfg.parallel_max_workers,
        cfg.parallel_memory_mb,
        bytes_per_worker,
    )
    use_processes = bool(
        workers > 1
        and cfg.membership_processes
        and cfg.use_leiden
        and has_leiden()
    )
    if use_processes:
        # Reserve room for each spawned Python/NumPy/SciPy/igraph worker process.
        process_bytes = bytes_per_worker + 192 * 1024 * 1024
        workers = resolve_workers(
            cfg.n_jobs,
            runs,
            cfg.parallel_max_workers,
            cfg.parallel_memory_mb,
            process_bytes,
        )
        use_processes = workers > 1
    elif cfg.use_leiden and has_leiden():
        # Without process isolation the outer Leiden-bearing runs stay serial, exactly as in
        # the pre-1.1.1 engine (and as documented for ``membership_processes=False``). Inner
        # Monte-Carlo threading still follows ``cfg.n_jobs`` because ``workers`` is now 1.
        workers = 1

    def tasks():
        """Generate independent global membership samples and explicit RNG seeds."""
        for _ in range(runs):
            indices = np.sort(
                rng.choice(N, size=sample_size, replace=False)
            ).astype(np.int64, copy=False)
            seed = int(rng.integers(0, np.iinfo(np.int64).max, dtype=np.int64))
            yield indices, seed

    def one(task):
        """Build one membership tree with the shared exact spatial index."""
        indices, seed = task
        local_cfg = copy.copy(cfg)
        local_cfg.n_jobs = 1 if workers > 1 else cfg.n_jobs
        local_cfg.parallel_max_workers = 1 if workers > 1 else cfg.parallel_max_workers
        local_rng = np.random.default_rng(seed)
        local_profiler = ExecutionProfiler(enabled=cfg.profile)
        root = build_tree(
            None,
            X,
            indices,
            local_cfg,
            None,
            local_rng,
            internal_stability=cfg.pi_full_stability,
            spatial_index=spatial_index,
            profiler=local_profiler,
        )
        _, sub_basins, _ = extract_clusters(root, N, halo_noise=cfg.halo_noise)
        return indices, sub_basins, {}, local_profiler.report()

    def accumulate(indices, sub_basins, worker_stats, worker_profile):
        """Accumulate point membership from exact basin-overlap counts."""
        present[indices] += 1.0
        reference_counts = np.bincount(
            reference_membership[indices][reference_membership[indices] >= 0],
            minlength=C,
        )
        for sub_basin in sub_basins.values():
            sub_basin = np.asarray(sub_basin, dtype=np.int64)
            best_column, best_overlap, intersections = _best_reference_overlap(
                sub_basin,
                reference_membership,
                reference_counts,
                C,
            )
            if best_overlap >= cfg.overlap_threshold and intersections[best_column] > 0:
                pi_counts[sub_basin, best_column] += 1.0
        if profiler is not None:
            for name, value in worker_stats.items():
                profiler.increment(f"membership_spatial_{name}", value)
            profiler.merge(worker_profile)

    if use_processes:
        # Shared memory avoids copying the full catalogue into every worker.
        shared = shared_memory.SharedMemory(create=True, size=X.nbytes)
        shared_array = np.ndarray(X.shape, dtype=X.dtype, buffer=shared.buf)
        shared_array[:] = X
        local_cfg = copy.copy(cfg)
        local_cfg.n_jobs = 1
        local_cfg.parallel_max_workers = 1
        try:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_context("spawn"),
                initializer=_membership_process_initializer,
                initargs=(shared.name, X.shape, X.dtype.str, local_cfg),
            ) as executor:
                results = ordered_process_map(
                    executor,
                    _membership_process_task,
                    tasks(),
                    max_pending=workers * 2,
                )
                for indices, sub_basins, worker_stats, worker_profile in results:
                    accumulate(indices, sub_basins, worker_stats, worker_profile)
        finally:
            shared.close()
            shared.unlink()
        if profiler is not None:
            profiler.increment("membership_process_workers", workers)
    else:
        results = ordered_thread_map(one, tasks(), workers)
        for indices, sub_basins, worker_stats, worker_profile in results:
            accumulate(indices, sub_basins, worker_stats, worker_profile)
        if profiler is not None:
            profiler.increment("membership_thread_workers", workers)
    if profiler is not None:
        profiler.increment("global_membership_runs", runs)

    den = np.maximum(present, 1.0)
    return pi_counts.sum(1) / den, pi_counts / den[:, None], ref_labels

