# Dataset friendly names, their index number in the UCI repository and their positive class labels (for binary classification)
DATASETS = {
    "mushrooms": {"id": 73, "positive_classes": ("p",)},
    "credit_cards": {
        "id": 350,
        "positive_classes": (1,),
    },
    "bank_marketing": {"id": 222, "positive_classes": ("yes",)},
    "heart_diseases": {"id": 45, "positive_classes": (1, 2, 3, 4)},
}

# Column names to drop from feature types
COL_ROLES_TO_DROP = ("ID", "Target")

# Random Forest hyperparameters - 'None' for no limit
# N_TREES = [10, 50, 100]
N_TREES = [10]
# MAX_DEPTHS = [5, 10, 15, None]
MAX_DEPTHS = [5]
# TOURNAMENT_SIZES = [2, 3, 5]
TOURNAMENT_SIZES = [2]

# Feature types to be considered categorical
CATEGORICAL_FEATURES = ("Categorical", "Binary")

# Feature types to be considered numerical
NUMERICAL_FEATURES = ("Integer", "Real")

# Feature types to be converted to one-hot encoding
ONE_HOT_FEATURES = ("Date",)

# Number of folds for k-fold cross validation
FOLD_SPLIT_K_NUMBER = 5

# Number of runs for each experiment (with different random seeds)
# TEST_RUN_COUNT = 25
TEST_RUN_COUNT = 3
