# Yan Korzun, Michał Rusinek

from collections import Counter
from algorythms.decision_tree import DecisionTree
import numpy as np
from utils.sampling import bootstrap_sample
from utils.timing import timeit


class RandomForest:
    def __init__(
        self,
        n_trees=10,
        max_depth=None,
        min_samples_split=2,
        tournament_size=2,
        feature_types=None,
        split_strategy="tournament",
    ):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tournament_size = tournament_size
        self.feature_types = feature_types
        self.split_strategy = split_strategy

        self.trees = []

    @timeit
    def fit(self, X, y):
        self.trees = []

        for _ in range(self.n_trees):
            X_sample, y_sample = bootstrap_sample(X, y)

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                tournament_size=self.tournament_size,
                feature_types=self.feature_types,
                split_strategy=self.split_strategy,
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        tree_preds = tree_preds.T

        final_preds = []

        for preds in tree_preds:
            most_common = Counter(preds).most_common(1)[0][0]
            final_preds.append(most_common)

        return np.array(final_preds)
