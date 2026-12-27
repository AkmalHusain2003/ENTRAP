# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np
cimport numpy as cnp


def compute_stability(object condensed_tree):
    """Compute HDBSCAN cluster stability and direct-child death lambdas."""
    tree = np.asarray(condensed_tree)
    if tree.size == 0:
        return {}, np.zeros(0, dtype=np.float64)

    children = tree["child"].astype(np.intp, copy=False)
    parents = tree["parent"].astype(np.intp, copy=False)
    sizes = tree["child_size"].astype(np.intp, copy=False)
    lambdas = tree["lambda_val"].astype(np.float64, copy=False)
    smallest_cluster = int(parents.min())
    largest_child = max(int(children.max()), int(parents.max()))

    births = np.full(largest_child + 1, np.nan, dtype=np.float64)
    for child, value in zip(children, lambdas):
        if np.isnan(births[child]) or value < births[child]:
            births[child] = value
    births[smallest_cluster] = 0.0

    stability = {}
    deaths = np.zeros(largest_child + 1, dtype=np.float64)
    for parent, value, child_size in zip(parents, lambdas, sizes):
        parent = int(parent)
        value = float(value)
        stability[parent] = stability.get(parent, 0.0) + (value - births[parent]) * int(child_size)
        if value > deaths[parent]:
            deaths[parent] = value
    return stability, deaths
