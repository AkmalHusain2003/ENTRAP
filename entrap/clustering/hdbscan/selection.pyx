# cython: language_level=3, boundscheck=False, wraparound=False, nonecheck=False, cdivision=True
# HDBSCAN* method references: Campello et al. (2013, 2015); see README.md.

import numpy as np


def select_eom_clusters(object condensed_tree, dict stability):
    """Select a non-overlapping cluster set by HDBSCAN Excess of Mass.

    This implements the default HDBSCAN selection configuration used by
    ENTRAP: EOM, no single root cluster, no epsilon threshold, and no maximum
    cluster size.
    """
    tree = np.asarray(condensed_tree)
    if tree.size == 0 or not stability:
        return set()

    root = min(int(x) for x in tree["parent"])
    cluster_mask = tree["child_size"] > 1
    cluster_tree = tree[cluster_mask]

    parent_to_children = {}
    for parent, child in zip(cluster_tree["parent"], cluster_tree["child"]):
        parent_to_children.setdefault(int(parent), []).append(int(child))

    node_list = sorted((int(node) for node in stability.keys()), reverse=True)
    if node_list:
        node_list = node_list[:len(node_list) - 1]  # Exclude the root.

    selected = {node: True for node in node_list}
    mutable_stability = dict(stability)

    for node in node_list:
        subtree_stability = 0.0
        for child in parent_to_children.get(node, ()):
            subtree_stability += mutable_stability.get(child, 0.0)

        if subtree_stability > mutable_stability.get(node, 0.0):
            selected[node] = False
            mutable_stability[node] = subtree_stability
        else:
            # Choosing a cluster excludes every descendant cluster.
            queue = [node]
            cursor = 0
            while cursor < len(queue):
                current = queue[cursor]
                cursor += 1
                for child in parent_to_children.get(current, ()):
                    selected[child] = False
                    queue.append(child)

    return {node for node, keep in selected.items() if keep}
