# Yan Korzun, Michał Rusinek

import numpy as np
import math


def entropy(n, ones):
    if n == 0:
        return 0.0
    # probablity of 1 and 0
    p1 = ones / n
    p0 = 1.0 - p1
    if p1 == 0.0 or p0 == 0.0:
        return 0.0
    return -(p1 * math.log2(p1) + p0 * math.log2(p0))


def information_gain(H_parent, n_l, ones_l, n_r, ones_r, n_total):
    if n_l == 0 or n_r == 0:
        return 0.0

    w_left = n_l / n_total
    w_right = n_r / n_total

    H_children = w_left * entropy(n_l, ones_l) + w_right * entropy(n_r, ones_r)

    return H_parent - H_children


def split_indices(X, indices, feature_idx, threshold, is_categorical):
    values = X[indices, feature_idx]
    if is_categorical:
        left_mask = values == threshold
    else:
        left_mask = values < threshold

    return indices[left_mask], indices[~left_mask]


def evaluate_split_ig(
    values, y_node, threshold, is_categorical, H_parent, ones_total, n_total
):
    if is_categorical:
        left_mask = values == threshold
    else:
        left_mask = values < threshold

    n_l = np.count_nonzero(left_mask)
    n_r = n_total - n_l

    if n_l == 0 or n_r == 0:
        return -1.0

    ones_l = np.count_nonzero(y_node & left_mask)
    ones_r = ones_total - ones_l

    return information_gain(H_parent, n_l, ones_l, n_r, ones_r, n_total)


def generate_random_test(X, indices, feature_types):
    n_features = X.shape[1]

    feature_idx = np.random.randint(0, n_features)
    is_categorical = feature_types[feature_idx]

    values = X[indices, feature_idx]

    if is_categorical:
        idx = np.random.randint(0, len(values))
        threshold = values[idx]
    else:
        if len(values) < 2:
            threshold = values[0]
        else:
            idx1 = np.random.randint(0, len(values))
            v1 = values[idx1]

            different_values = values[values != v1]

            if len(different_values) == 0:
                threshold = v1
            else:
                idx2 = np.random.randint(0, len(different_values))
                v2 = different_values[idx2]
                threshold = (v1 + v2) / 2.0

    return feature_idx, threshold, is_categorical, values


def tournament_selection(
    X, y, indices, feature_types, tournament_size, H_parent, ones_total, y_node
):
    best_test = None
    best_ig = -1
    n_total = len(indices)

    for _ in range(tournament_size):
        feature_idx, threshold, is_categorical, values = generate_random_test(
            X, indices, feature_types
        )

        ig = evaluate_split_ig(
            values, y_node, threshold, is_categorical, H_parent, ones_total, n_total
        )

        if ig > best_ig:
            best_ig = ig
            best_test = (feature_idx, threshold, is_categorical)

    return best_test


def best_split_full_search(X, y, indices, feature_types, H_parent, ones_total, y_node):
    best_ig = -1
    best_split = None
    n_total = len(indices)

    n_features = X.shape[1]

    feature_subset_size = int(np.sqrt(n_features))

    feature_indices = np.random.choice(n_features, feature_subset_size, replace=False)

    for feature_idx in feature_indices:

        is_categorical = feature_types[feature_idx]
        values = X[indices, feature_idx]

        if is_categorical:
            thresholds = np.unique(values)
        else:
            unique_vals = np.unique(values)
            if len(unique_vals) < 2:
                continue
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2
            MAX_THRESHOLDS = 50

            if len(thresholds) > MAX_THRESHOLDS:
                thresholds = np.random.choice(thresholds, MAX_THRESHOLDS, replace=False)

        for threshold in thresholds:
            ig = evaluate_split_ig(
                values, y_node, threshold, is_categorical, H_parent, ones_total, n_total
            )

            if ig > best_ig:
                best_ig = ig
                best_split = (feature_idx, threshold, is_categorical)

    return best_split


class Node:
    def __init__(self, depth=0):
        self.depth = depth
        self.feature_idx = None
        self.threshold = None
        self.is_categorical = None

        self.left = None  #   if
        self.right = None  # not leaf

        self.label = None  # if leaf


class DecisionTree:
    def __init__(
        self,
        max_depth=None,
        min_samples_split=2,
        tournament_size=2,
        feature_types=None,
        split_strategy="tournament",
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tournament_size = tournament_size
        self.feature_types = feature_types
        self.root = None
        self.split_strategy = split_strategy

    def fit(self, X, y, indices=None):
        if y.dtype != bool:
            y = y.astype(bool)
        if indices is None:
            indices = np.arange(len(y))
        self.root = self._build_tree(X, y, indices, depth=0)

    def _build_tree(self, X, y, indices, depth):
        node = Node(depth)

        n_node = len(indices)
        y_node = y[indices]

        # stop conditions
        ones_total = np.count_nonzero(y_node)
        if ones_total == 0 or ones_total == n_node:
            node.label = 1 if y_node[0] else 0
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            node.label = self._majority_class(y_node)
            return node

        if n_node < self.min_samples_split:
            node.label = self._majority_class(y_node)
            return node

        H_parent = entropy(n_node, ones_total)

        if self.split_strategy == "tournament":
            split = tournament_selection(
                X,
                y,
                indices,
                self.feature_types,
                self.tournament_size,
                H_parent,
                ones_total,
                y_node,
            )
        else:
            split = best_split_full_search(
                X, y, indices, self.feature_types, H_parent, ones_total, y_node
            )

        if split is None:
            node.label = self._majority_class(y_node)
            return node

        feature_idx, threshold, is_categorical = split

        left_indices, right_indices = split_indices(
            X, indices, feature_idx, threshold, is_categorical
        )

        if len(left_indices) == 0 or len(right_indices) == 0:
            node.label = self._majority_class(y_node)
            return node

        node.feature_idx = feature_idx
        node.threshold = threshold
        node.is_categorical = is_categorical

        node.left = self._build_tree(X, y, left_indices, depth + 1)
        node.right = self._build_tree(X, y, right_indices, depth + 1)

        return node

    def _majority_class(self, y):
        if len(y) == 0:
            return 0
        return 1 if np.mean(y) >= 0.5 else 0

    def predict(self, X):
        preds = np.zeros(X.shape[0], dtype=int)
        self._predict_all(X, self.root, np.arange(X.shape[0]), preds)
        return preds

    def _predict_all(self, X, node, indices, preds):
        if len(indices) == 0:
            return

        if node.label is not None:
            preds[indices] = node.label
            return

        if node.is_categorical:
            left_mask = X[indices, node.feature_idx] == node.threshold
        else:
            left_mask = X[indices, node.feature_idx] < node.threshold

        left_indices = indices[left_mask]
        right_indices = indices[~left_mask]

        if len(left_indices) > 0:
            self._predict_all(X, node.left, left_indices, preds)
        if len(right_indices) > 0:
            self._predict_all(X, node.right, right_indices, preds)
