import numpy as np
from collections import Counter


def entropy(y):
    counts = np.bincount(y)
    probs = counts[counts > 0] / len(y)
    return -np.sum(probs * np.log2(probs))


def information_gain(y, y_left, y_right):
    if len(y_left) == 0 or len(y_right) == 0:
        return 0

    H_parent = entropy(y)

    w_left = len(y_left) / len(y)
    w_right = len(y_right) / len(y)

    H_children = w_left * entropy(y_left) + w_right * entropy(y_right)

    return H_parent - H_children


def split_dataset(X, y, feature_idx, threshold, is_categorical):
    if is_categorical:
        left_mask = X[:, feature_idx] == threshold
    else:
        left_mask = X[:, feature_idx] < threshold

    right_mask = ~left_mask

    return (X[left_mask], y[left_mask], X[right_mask], y[right_mask])


def generate_random_test(X, feature_types):
    n_features = X.shape[1]

    feature_idx = np.random.randint(0, n_features)
    is_categorical = feature_types[feature_idx]

    values = X[:, feature_idx]

    if is_categorical:
        threshold = np.random.choice(values)
    else:
        unique_vals = np.unique(values)
        if len(unique_vals) == 1:
            threshold = unique_vals[0]
        else:
            idx = np.random.randint(0, len(unique_vals) - 1)
            threshold = (unique_vals[idx] + unique_vals[idx + 1]) / 2

    return feature_idx, threshold, is_categorical


def tournament_selection(X, y, feature_types, tournament_size=2):
    best_test = None
    best_ig = -1

    for _ in range(tournament_size):
        feature_idx, threshold, is_categorical = generate_random_test(X, feature_types)

        X_l, y_l, X_r, y_r = split_dataset(X, y, feature_idx, threshold, is_categorical)

        ig = information_gain(y, y_l, y_r)

        if ig > best_ig:
            best_ig = ig
            best_test = (feature_idx, threshold, is_categorical)

    return best_test


def best_split_full_search(X, y, feature_types):
    best_ig = -1
    best_split = None

    n_features = X.shape[1]

    feature_subset_size = int(np.sqrt(n_features))

    feature_indices = np.random.choice(
        n_features,
        feature_subset_size,
        replace=False
    )

    for feature_idx in feature_indices:

        is_categorical = feature_types[feature_idx]
        values = X[:, feature_idx]

        if is_categorical:
            thresholds = np.unique(values)
        else:
            unique_vals = np.unique(values)
            if len(unique_vals) < 2:
                continue
            thresholds = (unique_vals[:-1] + unique_vals[1:]) / 2
            MAX_THRESHOLDS = 50

            if len(thresholds) > MAX_THRESHOLDS:
                thresholds = np.random.choice(
                thresholds,
                MAX_THRESHOLDS,
                replace=False
            )

        for threshold in thresholds:
            X_l, y_l, X_r, y_r = split_dataset(
                X, y, feature_idx, threshold, is_categorical
            )

            ig = information_gain(y, y_l, y_r)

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

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _build_tree(self, X, y, depth):
        node = Node(depth)

        # stop conditions
        if len(set(y)) == 1:
            node.label = y[0]
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            node.label = self._majority_class(y)
            return node

        if len(y) < self.min_samples_split:
            node.label = self._majority_class(y)
            return node

        if self.split_strategy == "tournament":
            split = tournament_selection(X, y, self.feature_types, self.tournament_size)
        else:
            split = best_split_full_search(X, y, self.feature_types)

        if split is None:
            node.label = self._majority_class(y)
            return node

        feature_idx, threshold, is_categorical = split

        X_l, y_l, X_r, y_r = split_dataset(X, y, feature_idx, threshold, is_categorical)

        if len(y_l) == 0 or len(y_r) == 0:
            node.label = self._majority_class(y)
            return node

        node.feature_idx = feature_idx
        node.threshold = threshold
        node.is_categorical = is_categorical

        node.left = self._build_tree(X_l, y_l, depth + 1)
        node.right = self._build_tree(X_r, y_r, depth + 1)

        return node

    def _majority_class(self, y):
        return Counter(y).most_common(1)[0][0]

    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def _predict_one(self, x, node):
        if node.label is not None:
            return node.label

        if node.is_categorical:
            if x[node.feature_idx] == node.threshold:
                return self._predict_one(x, node.left)
            else:
                return self._predict_one(x, node.right)
        else:
            if x[node.feature_idx] < node.threshold:
                return self._predict_one(x, node.left)
            else:
                return self._predict_one(x, node.right)
