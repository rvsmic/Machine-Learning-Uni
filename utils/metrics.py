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

def confusion_stats(y_true, y_pred, positive_class=1):
    matrix = confusion_matrix(y_true, y_pred)

    tp = matrix[positive_class][positive_class]

    tn = 0
    fp = 0
    fn = 0

    for true_class in matrix:
        for pred_class in matrix[true_class]:

            if true_class != positive_class and pred_class != positive_class:
                tn += matrix[true_class][pred_class]

            elif true_class != positive_class and pred_class == positive_class:
                fp += matrix[true_class][pred_class]

            elif true_class == positive_class and pred_class != positive_class:
                fn += matrix[true_class][pred_class]

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn
    }