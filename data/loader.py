import numpy as np

def load_mushroom(path):
    data = []

    with open(path, "r") as f:
        for line in f:
            row = line.strip().split(",")
            data.append(row)

    data = np.array(data)

    y_raw = data[:, 0]
    X_raw = data[:, 1:]

    y = np.array([1 if val == "p" else 0 for val in y_raw])

    X = np.zeros_like(X_raw, dtype=int)

    for col in range(X_raw.shape[1]):
        values = X_raw[:, col]
        unique = list(set(values))
        mapping = {val: i for i, val in enumerate(unique)}

        X[:, col] = [mapping[v] for v in values]

    feature_types = [True] * X.shape[1]

    return X, y, feature_types