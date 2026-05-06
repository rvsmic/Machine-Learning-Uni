import numpy as np
from data.loader import load_mushroom
from algorythms.random_forest import RandomForest
from utils.metrics import accuracy
from utils.validation import k_fold_split

X, y, feature_types = load_mushroom("data/agaricus-lepiota.data")

classic_scores = []
tournament_scores = []

for run in range(1):

    np.random.seed(run)

    classic_fold_scores = []
    tournament_fold_scores = []

    # 5-fold cross validation
    for X_train, y_train, X_test, y_test in k_fold_split(X, y, k=5):

        # classic rf
        classic_model = RandomForest(
            n_trees=20,
            max_depth=10,
            feature_types=feature_types,
            split_strategy="classic"
        )

        classic_model.fit(X_train, y_train)
        classic_preds = classic_model.predict(X_test)
        classic_acc = accuracy(y_test, classic_preds)
        classic_fold_scores.append(classic_acc)


        # tournament rf
        tournament_model = RandomForest(
            n_trees=20,
            max_depth=10,
            tournament_size=2,
            feature_types=feature_types,
            split_strategy="tournament"  
        )

        tournament_model.fit(X_train, y_train)
        tournament_preds = tournament_model.predict(X_test)
        tournament_acc = accuracy(y_test, tournament_preds)
        tournament_fold_scores.append(tournament_acc)

    classic_scores.append(np.mean(classic_fold_scores))
    tournament_scores.append(np.mean(tournament_fold_scores))


print("\nCLASSIC RF")
print("Mean:", np.mean(classic_scores))
print("Std:", np.std(classic_scores))
print("Min:", np.min(classic_scores))
print("Max:", np.max(classic_scores))


print("\nTOURNAMENT RF")
print("Mean:", np.mean(tournament_scores))
print("Std:", np.std(tournament_scores))
print("Min:", np.min(tournament_scores))
print("Max:", np.max(tournament_scores))
