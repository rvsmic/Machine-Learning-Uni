import numpy as np

def train_test_split(X, y, test_size=0.2, shuffle=True):
    n = len(X)
    indices = np.arange(n)

    if shuffle:
        np.random.shuffle(indices)

    split_idx = int(n * (1 - test_size))

    train_idx = indices[:split_idx]
    test_idx = indices[split_idx:]

    return (
        X[train_idx], y[train_idx],
        X[test_idx], y[test_idx]
    )

import numpy as np

def k_fold_split(X, y, k=5, shuffle=True):
    n = len(X)

    indices = np.arange(n)

    if shuffle:
        np.random.shuffle(indices)

    folds = np.array_split(indices, k)

    for i in range(k):
        test_idx = folds[i]

        train_idx = np.concatenate([
            folds[j] for j in range(k) if j != i
        ])

        yield (
            X[train_idx],
            y[train_idx],
            X[test_idx],
            y[test_idx]
        )