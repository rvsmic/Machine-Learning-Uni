# Yan Korzun, Michał Rusinek

import numpy as np


def bootstrap_sample(X, y):
    n = len(X)
    indices = np.random.choice(n, size=n, replace=True)
    return X[indices], y[indices]
