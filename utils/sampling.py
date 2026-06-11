# Yan Korzun, Michał Rusinek

import numpy as np


def bootstrap_indices(n):
    return np.random.randint(0, n, size=n)
