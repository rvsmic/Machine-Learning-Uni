import numpy as np


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def confusion_matrix(y_true, y_pred):
    classes = np.unique(y_true)
    matrix = {c: {c2: 0 for c2 in classes} for c in classes}

    for yt, yp in zip(y_true, y_pred):
        matrix[yt][yp] += 1

    return matrix


def f1_score(y_true, y_pred, positive_class=1):
    tp = np.sum((y_true == positive_class) & (y_pred == positive_class))
    fp = np.sum((y_true != positive_class) & (y_pred == positive_class))
    fn = np.sum((y_true == positive_class) & (y_pred != positive_class))

    if tp == 0:
        return 0

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)

    if precision + recall == 0:
        return 0

    return 2 * (precision * recall) / (precision + recall)
