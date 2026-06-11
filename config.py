# Yan Korzun, Michał Rusinek

# Dataset friendly names, their index number in the UCI repository and their positive class labels (for binary classification)
DATASETS = {
    "mushrooms": {"id": 73, "positive_classes": ("p",)},
    "credit_cards": {
        "id": 350,
        "positive_classes": (1,),
    },
    "bank_marketing": {"id": 222, "positive_classes": ("yes",)},
    "heart_diseases": {"id": 45, "positive_classes": (1, 2, 3, 4)},
    "spambase": {"id": 94, "positive_classes": (1,)},
    "sonar": {"id": 151, "positive_classes": ("M",)},
}

# Column names to drop from feature types
COL_ROLES_TO_DROP = ("ID", "Target")

# Feature types to be considered categorical
CATEGORICAL_FEATURES = ("Categorical", "Binary")

# Feature types to be considered numerical
NUMERICAL_FEATURES = ("Integer", "Real", "Continuous")

# Feature types to be converted to one-hot encoding
ONE_HOT_FEATURES = ("Date",)

# Number of folds for k-fold cross validation
FOLD_SPLIT_K_NUMBER = 5

# Number of runs for each experiment (with different random seeds)
TEST_RUN_COUNT = 25

# Default Random Forest hyperparameters - 'None' for no limit
DEFAULT_RF_CONFIG = {
    "n_trees": [10, 50, 100],
    "max_depths": [5, 10, 15, None],
    "tournament_sizes": [2, 3, 5],
    "output_file": "results/default_analysis.csv",
}

# General algorythms comparison
GENERAL_ANALYSIS_RF_CONFIG = {
    "datasets": [
        "mushrooms",
        "credit_cards",
        "bank_marketing",
        "heart_diseases",
        "spambase",
        "sonar",
    ],
    "n_trees": [100],
    "max_depths": [None],
    "tournament_sizes": [2],
    "output_file": "results/general_analysis.csv",
}

# Analyzing depth influence
DEPTH_ANALYSIS_RF_CONFIG = {
    "datasets": ["spambase", "sonar"],
    "n_trees": [100],
    "max_depths": [2, 5, 10, None],
    "tournament_sizes": [2],
    "output_file": "results/depth_analysis.csv",
}

# Analyzing influence of tree number
TREE_NUMBER_ANALYSIS_RF_CONFIG = {
    "datasets": ["spambase", "sonar"],
    "n_trees": [10, 50, 100, 200],
    "max_depths": [None],
    "tournament_sizes": [2],
    "output_file": "results/tree_number_analysis.csv",
}

# Analyzing influence of tournament size
TOURNAMENT_SIZE_ANALYSIS_RF_CONFIG = {
    "datasets": ["spambase", "sonar"],
    "n_trees": [100],
    "max_depths": [None],
    "tournament_sizes": [2, 5, 10],
    "output_file": "results/tournament_size_analysis.csv",
}
