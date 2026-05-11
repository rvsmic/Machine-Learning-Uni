import numpy as np
from ucimlrepo import fetch_ucirepo
from config import (
    DATASETS,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    ONE_HOT_FEATURES,
    COL_ROLES_TO_DROP,
)


def fetch_dataset(id):
    """Fetches dataset from UCI repository by ID and returns features, targets and feature types"""

    print(f"Fetching dataset with ID {id} from UCI repository...", end=" ")
    dataset = fetch_ucirepo(id=id)
    print("Success!")
    raw_types = dataset.variables.type
    # drop columns from types with roles we don't want
    feature_types = [
        raw_types[i]
        for i in range(len(raw_types))
        if dataset.variables.role[i] not in COL_ROLES_TO_DROP
    ]

    return (
        dataset.data.features.values,
        dataset.data.targets.values,
        feature_types,
    )


def load_dataset(dataset_name):
    """Loads dataset by name, processes features and returns X, y and feature types (list of booleans indicating if feature is categorical)"""

    dataset_info = DATASETS.get(dataset_name)
    if not dataset_info:
        raise ValueError(f"Dataset '{dataset_name}' not found in configuration")

    X_raw, y_raw, feature_types = fetch_dataset(dataset_info["id"])
    print(
        f"Dataset '{dataset_name}' loaded with shape {X_raw.shape} and {len(feature_types)} features"
    )
    if len(feature_types) != X_raw.shape[1]:
        raise ValueError(
            f"Number of feature types ({len(feature_types)}) does not match number of features ({X_raw.shape[1]})"
        )

    col_idxs_to_drop = []
    for col_idx, ft in enumerate(feature_types.copy()):
        if ft in CATEGORICAL_FEATURES:
            col = X_raw[:, col_idx]
            mask_missing = np.array(
                [
                    (isinstance(v, float) and np.isnan(v))
                    or v is None
                    or str(v).strip() == ""
                    for v in col
                ]
            )
            col_str = col.astype(str)
            col_str[mask_missing] = "NaN"

            unique_vals = np.unique(col_str)
            mapping = {val: idx for idx, val in enumerate(unique_vals)}

            X_raw[:, col_idx] = [mapping[val] for val in col_str]
            feature_types[col_idx] = True
        elif ft in NUMERICAL_FEATURES:
            feature_types[col_idx] = False
        elif ft in ONE_HOT_FEATURES:
            for unique_val in np.unique(X_raw[:, col_idx]):
                new_col = (X_raw[:, col_idx] == unique_val).astype(int)
                X_raw = np.hstack((X_raw, new_col.reshape(-1, 1)))
                feature_types.append(True)
            col_idxs_to_drop.append(col_idx)
        else:
            raise ValueError(f"Unknown feature type: {ft} for column {col_idx}")

    if col_idxs_to_drop:
        X_raw = np.delete(X_raw, col_idxs_to_drop, axis=1)
        feature_types = [
            ft for idx, ft in enumerate(feature_types) if idx not in col_idxs_to_drop
        ]

    y = np.array([1 if val in dataset_info["positive_classes"] else 0 for val in y_raw])

    print(
        f"Processed dataset '{dataset_name}' with {X_raw.shape[1]} features (after one-hot encoding) and {len(feature_types)} feature types"
    )
    return X_raw, y, feature_types
