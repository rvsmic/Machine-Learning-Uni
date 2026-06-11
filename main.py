# Yan Korzun, Michał Rusinek

import sys
import os
import pandas as pd
from config import (
    DATASETS,
    FOLD_SPLIT_K_NUMBER,
    TEST_RUN_COUNT,
    DEFAULT_RF_CONFIG,
    GENERAL_ANALYSIS_RF_CONFIG,
    DEPTH_ANALYSIS_RF_CONFIG,
    TREE_NUMBER_ANALYSIS_RF_CONFIG,
    TOURNAMENT_SIZE_ANALYSIS_RF_CONFIG,
)
from data.loader import load_dataset
import numpy as np
from algorythms.random_forest import RandomForest
from utils.validation import k_fold_split
from utils.metrics import accuracy, f1_score, confusion_stats
from tqdm import tqdm


def print_results(results, n_trees, max_depth, tournament_size):
    print(
        f"\nn_trees: {n_trees}, max_depth: {max_depth}, tournament_size: {tournament_size}"
    )
    df = pd.DataFrame(
        {
            "Accuracy Mean": [
                results["classic"]["accuracy"]["mean"],
                results["tournament"]["accuracy"]["mean"],
            ],
            "Accuracy Std": [
                results["classic"]["accuracy"]["std"],
                results["tournament"]["accuracy"]["std"],
            ],
            "Accuracy Min": [
                results["classic"]["accuracy"]["min"],
                results["tournament"]["accuracy"]["min"],
            ],
            "Accuracy Max": [
                results["classic"]["accuracy"]["max"],
                results["tournament"]["accuracy"]["max"],
            ],
            "F1 Mean": [
                results["classic"]["f1_score"]["mean"],
                results["tournament"]["f1_score"]["mean"],
            ],
            "F1 Std": [
                results["classic"]["f1_score"]["std"],
                results["tournament"]["f1_score"]["std"],
            ],
            "F1 Min": [
                results["classic"]["f1_score"]["min"],
                results["tournament"]["f1_score"]["min"],
            ],
            "F1 Max": [
                results["classic"]["f1_score"]["max"],
                results["tournament"]["f1_score"]["max"],
            ],
            "Fit Time Mean": [
                results["classic"]["fit_time"],
                results["tournament"]["fit_time"],
            ],
            "Mean TP": [results["classic"]["TP"], results["tournament"]["TP"]],
            "Mean TN": [results["classic"]["TN"], results["tournament"]["TN"]],
            "Mean FP": [results["classic"]["FP"], results["tournament"]["FP"]],
            "Mean FN": [results["classic"]["FN"], results["tournament"]["FN"]],
        },
        index=["CLASSIC RF", "TOURNAMENT RF"],
    )
    print(df.to_string(float_format=lambda x: f"{x:.2f}"))


def single_experiment(
    X, y, feature_types, n_trees, max_depth, tournament_size, run_count=25
):
    avg_classic_accuracy = []
    avg_tournament_accuracy = []
    avg_classic_f1 = []
    avg_tournament_f1 = []
    avg_classic_fit_times = []
    avg_tournament_fit_times = []
    avg_classic_tp = []
    avg_classic_tn = []
    avg_classic_fp = []
    avg_classic_fn = []
    avg_tournament_tp = []
    avg_tournament_tn = []
    avg_tournament_fp = []
    avg_tournament_fn = []

    for run in tqdm(range(run_count), desc="Running experiments"):
        np.random.seed(run)

        # cls = classic rf ; trn = tournament rf
        # accuracy
        cls_acc = []
        trn_acc = []
        # f1
        cls_f1 = []
        trn_f1 = []
        # fit times
        cls_fit_times = []
        trn_fit_times = []

        # 5-fold cross validation
        for X_train, y_train, X_test, y_test in k_fold_split(
            X, y, k=FOLD_SPLIT_K_NUMBER
        ):
            # classic rf
            classic_model = RandomForest(
                n_trees=n_trees,
                max_depth=max_depth,
                feature_types=feature_types,
                split_strategy="classic",
            )

            _, train_time = classic_model.fit(X_train, y_train)
            classic_preds = classic_model.predict(X_test)
            classic_cm = confusion_stats(y_test, classic_preds)

            avg_classic_tp.append(classic_cm["TP"])
            avg_classic_tn.append(classic_cm["TN"])
            avg_classic_fp.append(classic_cm["FP"])
            avg_classic_fn.append(classic_cm["FN"])

            classic_acc = accuracy(y_test, classic_preds)
            classic_f1 = f1_score(y_test, classic_preds)
            cls_acc.append(classic_acc)
            cls_f1.append(classic_f1)
            cls_fit_times.append(train_time)

            # tournament rf
            tournament_model = RandomForest(
                n_trees=n_trees,
                max_depth=max_depth,
                tournament_size=tournament_size,
                feature_types=feature_types,
                split_strategy="tournament",
            )

            _, train_time = tournament_model.fit(X_train, y_train)
            tournament_preds = tournament_model.predict(X_test)
            tournament_cm = confusion_stats(y_test, tournament_preds)

            avg_tournament_tp.append(tournament_cm["TP"])

            avg_tournament_tn.append(tournament_cm["TN"])

            avg_tournament_fp.append(tournament_cm["FP"])

            avg_tournament_fn.append(tournament_cm["FN"])
            tournament_acc = accuracy(y_test, tournament_preds)
            tournament_f1 = f1_score(y_test, tournament_preds)
            trn_acc.append(tournament_acc)
            trn_f1.append(tournament_f1)
            trn_fit_times.append(train_time)

        avg_classic_accuracy.append(np.mean(cls_acc))
        avg_tournament_accuracy.append(np.mean(trn_acc))
        avg_classic_f1.append(np.mean(cls_f1))
        avg_tournament_f1.append(np.mean(trn_f1))
        avg_classic_fit_times.append(np.mean(cls_fit_times))
        avg_tournament_fit_times.append(np.mean(trn_fit_times))
    return {
        "classic": {
            "accuracy": {
                "mean": np.mean(avg_classic_accuracy),
                "std": np.std(avg_classic_accuracy),
                "min": np.min(avg_classic_accuracy),
                "max": np.max(avg_classic_accuracy),
            },
            "f1_score": {
                "mean": np.mean(avg_classic_f1),
                "std": np.std(avg_classic_f1),
                "min": np.min(avg_classic_f1),
                "max": np.max(avg_classic_f1),
            },
            "fit_time": np.mean(avg_classic_fit_times),
            "TP": np.mean(avg_classic_tp),
            "TN": np.mean(avg_classic_tn),
            "FP": np.mean(avg_classic_fp),
            "FN": np.mean(avg_classic_fn),
        },
        "tournament": {
            "accuracy": {
                "mean": np.mean(avg_tournament_accuracy),
                "std": np.std(avg_tournament_accuracy),
                "min": np.min(avg_tournament_accuracy),
                "max": np.max(avg_tournament_accuracy),
            },
            "f1_score": {
                "mean": np.mean(avg_tournament_f1),
                "std": np.std(avg_tournament_f1),
                "min": np.min(avg_tournament_f1),
                "max": np.max(avg_tournament_f1),
            },
            "fit_time": np.mean(avg_tournament_fit_times),
            "TP": np.mean(avg_tournament_tp),
            "TN": np.mean(avg_tournament_tn),
            "FP": np.mean(avg_tournament_fp),
            "FN": np.mean(avg_tournament_fn),
        },
    }


def run_experiments(config=DEFAULT_RF_CONFIG):
    all_results = []

    datasets_to_run = config.get("datasets", DATASETS.keys())

    for dataset_name in datasets_to_run:
        pretty_name = dataset_name.replace("_", " ").capitalize()
        print(
            f"\n=== Results for '{pretty_name}' dataset (for {TEST_RUN_COUNT} runs) ==="
        )
        X, y, feature_types = load_dataset(dataset_name)
        for n_trees in config["n_trees"]:
            for max_depth in config["max_depths"]:
                for tournament_size in config["tournament_sizes"]:
                    results = single_experiment(
                        X,
                        y,
                        feature_types,
                        n_trees,
                        max_depth,
                        tournament_size,
                        run_count=TEST_RUN_COUNT,
                    )

                    all_results.append(
                        {
                            "dataset": dataset_name,
                            "n_trees": n_trees,
                            "max_depth": max_depth,
                            "tournament_size": tournament_size,
                            "classic_accuracy": results["classic"]["accuracy"]["mean"],
                            "classic_accuracy_std": results["classic"]["accuracy"][
                                "std"
                            ],
                            "classic_accuracy_min": results["classic"]["accuracy"][
                                "min"
                            ],
                            "classic_accuracy_max": results["classic"]["accuracy"][
                                "max"
                            ],
                            "tournament_accuracy": results["tournament"]["accuracy"][
                                "mean"
                            ],
                            "tournament_accuracy_std": results["tournament"][
                                "accuracy"
                            ]["std"],
                            "tournament_accuracy_min": results["tournament"][
                                "accuracy"
                            ]["min"],
                            "tournament_accuracy_max": results["tournament"][
                                "accuracy"
                            ]["max"],
                            "classic_f1": results["classic"]["f1_score"]["mean"],
                            "classic_f1_std": results["classic"]["f1_score"]["std"],
                            "classic_f1_min": results["classic"]["f1_score"]["min"],
                            "classic_f1_max": results["classic"]["f1_score"]["max"],
                            "tournament_f1": results["tournament"]["f1_score"]["mean"],
                            "tournament_f1_std": results["tournament"]["f1_score"][
                                "std"
                            ],
                            "tournament_f1_min": results["tournament"]["f1_score"][
                                "min"
                            ],
                            "tournament_f1_max": results["tournament"]["f1_score"][
                                "max"
                            ],
                            "classic_fit_time": results["classic"]["fit_time"],
                            "tournament_fit_time": results["tournament"]["fit_time"],
                            "classic_tp": results["classic"]["TP"],
                            "classic_tn": results["classic"]["TN"],
                            "classic_fp": results["classic"]["FP"],
                            "classic_fn": results["classic"]["FN"],
                            "tournament_tp": results["tournament"]["TP"],
                            "tournament_tn": results["tournament"]["TN"],
                            "tournament_fp": results["tournament"]["FP"],
                            "tournament_fn": results["tournament"]["FN"],
                        }
                    )

                    print_results(results, n_trees, max_depth, tournament_size)

    if not os.path.exists("results"):
        os.makedirs("results")

    new_df = pd.DataFrame(all_results)
    output_file = config["output_file"]

    # Update only new datasets results
    if os.path.exists(output_file):
        old_df = pd.read_csv(output_file)
        datasets_run = new_df["dataset"].unique()
        old_df = old_df[~old_df["dataset"].isin(datasets_run)]
        final_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        final_df = new_df

    final_df.to_csv(output_file, index=False, float_format="%.2f")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        config_name = sys.argv[1]
        if config_name == "general":
            print("Running general analysis configuration...")
            print("Configuration:")
            for key, value in GENERAL_ANALYSIS_RF_CONFIG.items():
                print(f"  {key}: {value}")
            run_experiments(config=GENERAL_ANALYSIS_RF_CONFIG)
        elif config_name == "depth":
            print("Running depth analysis configuration...")
            print("Configuration:")
            for key, value in DEPTH_ANALYSIS_RF_CONFIG.items():
                print(f"  {key}: {value}")
            run_experiments(config=DEPTH_ANALYSIS_RF_CONFIG)
        elif config_name == "tree_number":
            print("Running tree number analysis configuration...")
            print("Configuration:")
            for key, value in TREE_NUMBER_ANALYSIS_RF_CONFIG.items():
                print(f"  {key}: {value}")
            run_experiments(config=TREE_NUMBER_ANALYSIS_RF_CONFIG)
        elif config_name == "tournament_size":
            print("Running tournament size analysis configuration...")
            print("Configuration:")
            for key, value in TOURNAMENT_SIZE_ANALYSIS_RF_CONFIG.items():
                print(f"  {key}: {value}")
            run_experiments(config=TOURNAMENT_SIZE_ANALYSIS_RF_CONFIG)
        else:
            print(
                f"Unknown config name '{config_name}'. Available options: general, depth, tree_number, tournament_size (or run without arguments for default configuration)"
            )
            exit(1)
    else:
        print("No config name provided. Running default configuration...")
        print("Configuration:")
        for key, value in DEFAULT_RF_CONFIG.items():
            print(f"  {key}: {value}")
        run_experiments(config=DEFAULT_RF_CONFIG)
