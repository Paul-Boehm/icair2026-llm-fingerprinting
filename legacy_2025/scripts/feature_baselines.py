from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


DEFAULT_CONFIGS = [(50, 1), (15, 5)]


def parse_sequence(value: object) -> list[int]:
    if isinstance(value, list):
        return [int(x) for x in value]
    try:
        parsed = ast.literal_eval(str(value))
        return [int(x) for x in parsed]
    except Exception:
        clean = str(value).replace("[", "").replace("]", "").replace("...", "")
        return [int(x.strip()) for x in clean.split(",") if x.strip().isdigit()]


def recurrence_gaps(seq: list[int]) -> list[int]:
    positions: dict[int, list[int]] = defaultdict(list)
    for idx, value in enumerate(seq):
        positions[value].append(idx)
    gaps: list[int] = []
    for indices in positions.values():
        gaps.extend((right - left) - 1 for left, right in zip(indices, indices[1:]))
    return gaps


def sequence_feature_dict(seq: list[int], max_len: int) -> dict[str, float]:
    seq = [x for x in seq[:max_len] if 1 <= x <= 10]
    features: dict[str, float] = {}

    for pos in range(10):
        value = seq[pos] if pos < len(seq) else None
        for number in range(1, 11):
            features[f"first10_pos{pos + 1}_is_{number}"] = float(value == number)

    adjacent_pairs = max(len(seq) - 1, 1)
    features["immediate_repeat_rate"] = (
        sum(1 for left, right in zip(seq, seq[1:]) if left == right) / adjacent_pairs
    )

    gaps = recurrence_gaps(seq)
    features["mean_recurrence_gap"] = float(np.mean(gaps)) if gaps else 0.0

    token_count = max(len(seq), 1)
    counts = np.bincount(seq, minlength=11)
    for number in range(1, 11):
        features[f"digit_freq_{number}"] = counts[number] / token_count

    pair_counts = np.zeros((10, 10), dtype=float)
    for left, right in zip(seq, seq[1:]):
        if 1 <= left <= 10 and 1 <= right <= 10:
            pair_counts[left - 1, right - 1] += 1
    pair_denominator = max(pair_counts.sum(), 1.0)
    pair_counts /= pair_denominator
    for left in range(1, 11):
        for right in range(1, 11):
            features[f"pair_freq_{left}_to_{right}"] = pair_counts[left - 1, right - 1]

    return features


def feature_group(feature_name: str) -> str:
    if feature_name.startswith("first10_"):
        return "first_10_numbers"
    if feature_name == "immediate_repeat_rate":
        return "repetition_coefficient"
    if feature_name == "mean_recurrence_gap":
        return "average_same_number_distance"
    if feature_name.startswith("digit_freq_"):
        return "number_frequency"
    if feature_name.startswith("pair_freq_"):
        return "number_pair_frequency"
    return "other"


def make_bags(
    df: pd.DataFrame,
    max_len: int,
    bag_size: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    feature_rows: list[np.ndarray] = []
    labels: list[str] = []
    feature_names: list[str] | None = None

    for model_name, group in df.groupby("model_name"):
        seqs = group["parsed_seq"].tolist()
        if len(seqs) < bag_size:
            continue
        num_bags = len(seqs) // bag_size
        seqs = seqs[: num_bags * bag_size]

        for bag_idx in range(num_bags):
            bag = seqs[bag_idx * bag_size : (bag_idx + 1) * bag_size]
            bag_features = [sequence_feature_dict(seq, max_len) for seq in bag]
            if feature_names is None:
                feature_names = list(bag_features[0].keys())
            row = np.array(
                [[features[name] for name in feature_names] for features in bag_features],
                dtype=float,
            ).mean(axis=0)
            feature_rows.append(row)
            labels.append(model_name)

    if feature_names is None:
        raise ValueError("No feature rows were generated.")

    groups = [feature_group(name) for name in feature_names]
    return np.vstack(feature_rows), np.array(labels), feature_names, groups


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    a_correct = pred_a == y_true
    b_correct = pred_b == y_true
    a_only = int(np.sum(a_correct & ~b_correct))
    b_only = int(np.sum(~a_correct & b_correct))
    discordant = a_only + b_only
    p_value = 1.0 if discordant == 0 else binomtest(a_only, discordant, 0.5).pvalue
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": p_value}


def run_config(
    df: pd.DataFrame,
    max_len: int,
    bag_size: int,
    seed: int,
    output_dir: Path,
    permutation_repeats: int,
) -> dict[str, object]:
    X, labels, feature_names, feature_groups = make_bags(df, max_len=max_len, bag_size=bag_size)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=10000, solver="lbfgs", random_state=seed),
    )
    rf = RandomForestClassifier(
        n_estimators=500,
        random_state=seed,
        n_jobs=-1,
        max_features="sqrt",
    )

    classifiers = {"logistic_regression": logreg, "random_forest": rf}
    predictions: dict[str, np.ndarray] = {}
    config_rows = []
    per_class_rows = []
    confusion_rows = []

    for classifier_name, classifier in classifiers.items():
        classifier.fit(X_train, y_train)
        y_pred = classifier.predict(X_test)
        predictions[classifier_name] = y_pred
        report = classification_report(
            y_test,
            y_pred,
            target_names=encoder.classes_,
            output_dict=True,
            zero_division=0,
        )
        config_rows.append(
            {
                "max_len": max_len,
                "bag_size": bag_size,
                "seed": seed,
                "classifier": classifier_name,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "n_features": len(feature_names),
                "accuracy": accuracy_score(y_test, y_pred),
                "f1_macro": f1_score(y_test, y_pred, average="macro"),
                "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            }
        )

        for label in encoder.classes_:
            metrics = report[label]
            per_class_rows.append(
                {
                    "max_len": max_len,
                    "bag_size": bag_size,
                    "seed": seed,
                    "classifier": classifier_name,
                    "model_name": label,
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1_score": metrics["f1-score"],
                    "support": metrics["support"],
                }
            )

        matrix = confusion_matrix(y_test, y_pred, labels=np.arange(len(encoder.classes_)))
        for true_idx, true_label in enumerate(encoder.classes_):
            for pred_idx, pred_label in enumerate(encoder.classes_):
                confusion_rows.append(
                    {
                        "max_len": max_len,
                        "bag_size": bag_size,
                        "seed": seed,
                        "classifier": classifier_name,
                        "true_label": true_label,
                        "predicted_label": pred_label,
                        "count": int(matrix[true_idx, pred_idx]),
                    }
                )

    rf_model = classifiers["random_forest"]
    rf_importance = np.asarray(rf_model.feature_importances_)
    importance_rows = [
        {
            "max_len": max_len,
            "bag_size": bag_size,
            "seed": seed,
            "feature": name,
            "feature_group": group,
            "rf_gini_importance": float(value),
        }
        for name, group, value in zip(feature_names, feature_groups, rf_importance)
    ]

    if permutation_repeats > 0:
        permutation = permutation_importance(
            rf_model,
            X_test,
            y_test,
            n_repeats=permutation_repeats,
            random_state=seed,
            n_jobs=-1,
        )
        for row, mean, std in zip(
            importance_rows,
            permutation.importances_mean,
            permutation.importances_std,
        ):
            row["rf_permutation_importance_mean"] = float(mean)
            row["rf_permutation_importance_std"] = float(std)

    lr_model = classifiers["logistic_regression"].named_steps["logisticregression"]
    coefficients = np.abs(lr_model.coef_).mean(axis=0)
    coefficient_rows = [
        {
            "max_len": max_len,
            "bag_size": bag_size,
            "seed": seed,
            "feature": name,
            "feature_group": group,
            "logreg_mean_abs_coefficient": float(value),
        }
        for name, group, value in zip(feature_names, feature_groups, coefficients)
    ]

    comparison = mcnemar_exact(
        y_test,
        predictions["logistic_regression"],
        predictions["random_forest"],
    )
    comparison.update({"max_len": max_len, "bag_size": bag_size, "seed": seed})

    pd.DataFrame(config_rows).to_csv(
        output_dir / f"summary_maxlen{max_len}_bag{bag_size}_seed{seed}.csv",
        index=False,
    )
    pd.DataFrame(per_class_rows).to_csv(
        output_dir / f"per_class_maxlen{max_len}_bag{bag_size}_seed{seed}.csv",
        index=False,
    )
    pd.DataFrame(confusion_rows).to_csv(
        output_dir / f"confusion_maxlen{max_len}_bag{bag_size}_seed{seed}.csv",
        index=False,
    )
    pd.DataFrame(importance_rows).to_csv(
        output_dir / f"rf_importance_maxlen{max_len}_bag{bag_size}_seed{seed}.csv",
        index=False,
    )
    pd.DataFrame(coefficient_rows).to_csv(
        output_dir / f"logreg_coefficients_maxlen{max_len}_bag{bag_size}_seed{seed}.csv",
        index=False,
    )

    return {
        "summary": config_rows,
        "per_class": per_class_rows,
        "confusion": confusion_rows,
        "rf_importance": importance_rows,
        "logreg_coefficients": coefficient_rows,
        "mcnemar_logreg_vs_rf": comparison,
    }


def parse_configs(values: list[str] | None) -> list[tuple[int, int]]:
    if not values:
        return DEFAULT_CONFIGS
    configs = []
    for value in values:
        max_len_text, bag_size_text = value.lower().replace("x", ",").split(",", 1)
        configs.append((int(max_len_text), int(bag_size_text)))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature-based Logistic Regression and Random Forest baselines."
    )
    parser.add_argument(
        "--csv",
        default="external/behavioralfingerprintingllms-CDF9/sequences_df.csv",
        help="Path to sequences_df.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default="output/feature_baselines",
        help="Directory for result CSV/JSON files.",
    )
    parser.add_argument(
        "--config",
        action="append",
        help="Configuration as MAX_LEN,BAG_SIZE. Can be repeated. Defaults to 50,1 and 15,5.",
    )
    parser.add_argument(
        "--seed",
        action="append",
        type=int,
        help="Random seed. Can be repeated. Defaults to 42.",
    )
    parser.add_argument(
        "--permutation-repeats",
        type=int,
        default=10,
        help="Permutation importance repeats for Random Forest. Use 0 to skip.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["parsed_seq"] = df["sequence"].apply(parse_sequence)
    df = df[df["parsed_seq"].map(len) >= 5].copy()

    all_results = []
    all_per_class = []
    all_confusion = []
    all_rf_importance = []
    all_logreg_coefficients = []
    all_comparisons = []

    for max_len, bag_size in parse_configs(args.config):
        for seed in args.seed or [42]:
            result = run_config(
                df,
                max_len=max_len,
                bag_size=bag_size,
                seed=seed,
                output_dir=output_dir,
                permutation_repeats=args.permutation_repeats,
            )
            all_results.extend(result["summary"])
            all_per_class.extend(result["per_class"])
            all_confusion.extend(result["confusion"])
            all_rf_importance.extend(result["rf_importance"])
            all_logreg_coefficients.extend(result["logreg_coefficients"])
            all_comparisons.append(result["mcnemar_logreg_vs_rf"])

    summary = pd.DataFrame(all_results)
    per_class = pd.DataFrame(all_per_class)
    confusion = pd.DataFrame(all_confusion)
    rf_importance = pd.DataFrame(all_rf_importance)
    logreg_coefficients = pd.DataFrame(all_logreg_coefficients)
    comparisons = pd.DataFrame(all_comparisons)

    rf_group_importance = (
        rf_importance.groupby(["max_len", "bag_size", "seed", "feature_group"], as_index=False)
        .agg(
            rf_gini_importance=("rf_gini_importance", "sum"),
            rf_permutation_importance_mean=(
                "rf_permutation_importance_mean",
                "sum",
            )
            if "rf_permutation_importance_mean" in rf_importance.columns
            else ("rf_gini_importance", "sum"),
        )
        .sort_values(["max_len", "bag_size", "seed", "rf_gini_importance"], ascending=[True, True, True, False])
    )
    logreg_group_coefficients = (
        logreg_coefficients.groupby(["max_len", "bag_size", "seed", "feature_group"], as_index=False)
        .agg(logreg_mean_abs_coefficient=("logreg_mean_abs_coefficient", "sum"))
        .sort_values(
            ["max_len", "bag_size", "seed", "logreg_mean_abs_coefficient"],
            ascending=[True, True, True, False],
        )
    )

    summary.to_csv(output_dir / "feature_baseline_summary.csv", index=False)
    per_class.to_csv(output_dir / "feature_baseline_per_class.csv", index=False)
    confusion.to_csv(output_dir / "feature_baseline_confusion.csv", index=False)
    rf_importance.to_csv(output_dir / "feature_baseline_rf_importance.csv", index=False)
    rf_group_importance.to_csv(output_dir / "feature_baseline_rf_group_importance.csv", index=False)
    logreg_coefficients.to_csv(output_dir / "feature_baseline_logreg_coefficients.csv", index=False)
    logreg_group_coefficients.to_csv(
        output_dir / "feature_baseline_logreg_group_coefficients.csv",
        index=False,
    )
    comparisons.to_csv(output_dir / "feature_baseline_mcnemar_logreg_vs_rf.csv", index=False)

    metadata = {
        "dataset": str(Path(args.csv).resolve()),
        "rows_after_filter": int(len(df)),
        "classes": sorted(df["model_name"].unique().tolist()),
        "features": {
            "first_10_numbers": "one-hot encoding of each of the first ten positions over values 1-10",
            "repetition_coefficient": "fraction of adjacent pairs x_i, x_{i+1} with identical values",
            "average_same_number_distance": "mean recurrence gap: intervening tokens between consecutive occurrences of the same number",
            "number_frequency": "relative unigram frequency for values 1-10",
            "number_pair_frequency": "relative ordered adjacent-pair frequency for values 1-10 x 1-10",
        },
        "split": "train_test_split(test_size=0.2, random_state=seed, stratify=labels), matching the LSTM notebook",
        "classifiers": {
            "logistic_regression": "StandardScaler + LogisticRegression(max_iter=10000, solver='lbfgs')",
            "random_forest": "RandomForestClassifier(n_estimators=500, max_features='sqrt')",
        },
    }
    (output_dir / "feature_baseline_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFeature baseline summary")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nRandom Forest grouped importance")
    print(rf_group_importance.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nLogistic Regression vs Random Forest McNemar exact test")
    print(comparisons.to_string(index=False, float_format=lambda x: f"{x:.4g}"))


if __name__ == "__main__":
    main()
