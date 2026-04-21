"""Experiment runner for the bagging project.

This module compares:
1. A single custom classification tree.
2. A custom bagging ensemble built from those trees.
3. A sklearn single-tree baseline.
4. A sklearn bagging baseline.

The default datasets are chosen to be easy to reproduce because they ship with
scikit-learn and therefore require no manual download step.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import BaggingClassifier as SklearnBaggingClassifier
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier
from tqdm import tqdm

from .bagging import BaggingClassifier
from .data import load_dataset, stratified_split
from .metrics import accuracy_score, misclassification_rate
from .tree import DecisionTreeClassifier


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the experiment script."""

    parser = argparse.ArgumentParser(
        description=(
            "Run classification experiments for the custom bagging project and "
            "compare the results with sklearn baselines."
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["breast_cancer", "wine"],
        help=(
            "Datasets to evaluate. Defaults to breast_cancer and wine. "
            "Iris is supported as a smoke-test dataset."
        ),
    )
    parser.add_argument(
        "--ensemble-sizes",
        nargs="+",
        type=int,
        default=[1, 10, 25, 50, 100],
        help="Bagging ensemble sizes to evaluate.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of repeated stratified train/test splits.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Fraction of the dataset reserved for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Base random seed used to derive per-repeat seeds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/classification"),
        help="Directory where CSV summaries and plots are written.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Optional maximum depth for both custom and sklearn trees.",
    )
    parser.add_argument(
        "--min-samples-split",
        type=int,
        default=2,
        help="Minimum number of samples required to split a node.",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=1,
        help="Minimum number of samples required in each leaf.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print supplemental status messages alongside the tqdm progress bar.",
    )
    return parser.parse_args()


def log_status(message: str, verbose: bool, verbose_only: bool = False) -> None:
    """Write a status message without breaking the tqdm progress display."""

    if verbose_only and not verbose:
        return
    tqdm.write(message)


def run_classification_experiments(args: argparse.Namespace) -> int:
    """Run the full experiment suite and write result artifacts."""

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tree_parameters = {
        "max_depth": args.max_depth,
        "min_samples_split": args.min_samples_split,
        "min_samples_leaf": args.min_samples_leaf,
    }

    raw_rows: list[dict[str, str | int | float]] = []
    total_work_units = len(args.datasets) * args.repeats * (1 + len(args.ensemble_sizes))

    log_status(
        (
            "Starting experiments with "
            f"datasets={args.datasets}, repeats={args.repeats}, "
            f"ensemble_sizes={args.ensemble_sizes}"
        ),
        verbose=args.verbose,
    )

    progress_bar = tqdm(total=total_work_units, desc="Running experiments", unit="step")

    try:
        for dataset_index, dataset_name in enumerate(args.datasets, start=1):
            dataset = load_dataset(dataset_name)
            log_status(
                f"Dataset {dataset_index}/{len(args.datasets)}: {dataset.name}",
                verbose=args.verbose,
                verbose_only=True,
            )

            for repeat in range(args.repeats):
                split_seed = args.random_state + repeat
                progress_bar.set_postfix(
                    dataset=dataset.name,
                    repeat=f"{repeat + 1}/{args.repeats}",
                    stage="single_tree",
                    refresh=True,
                )
                log_status(
                    f"  Repeat {repeat + 1}/{args.repeats} (seed={split_seed})",
                    verbose=args.verbose,
                    verbose_only=True,
                )
                X_train, X_test, y_train, y_test = stratified_split(
                    dataset.X,
                    dataset.y,
                    test_size=args.test_size,
                    random_state=split_seed,
                )

                # Fit the single-tree baselines once per split. The bagging
                # ensembles are evaluated separately for each ensemble size.
                custom_tree = DecisionTreeClassifier(**tree_parameters)
                custom_tree.fit(X_train, y_train)
                custom_tree_predictions = custom_tree.predict(X_test)

                sklearn_tree = SklearnDecisionTreeClassifier(
                    criterion="gini",
                    splitter="best",
                    random_state=split_seed,
                    **tree_parameters,
                )
                sklearn_tree.fit(X_train, y_train)
                sklearn_tree_predictions = sklearn_tree.predict(X_test)

                raw_rows.append(
                    make_result_row(
                        dataset=dataset.name,
                        repeat=repeat,
                        model="custom_tree",
                        ensemble_size=1,
                        y_true=y_test,
                        y_pred=custom_tree_predictions,
                    )
                )
                raw_rows.append(
                    make_result_row(
                        dataset=dataset.name,
                        repeat=repeat,
                        model="sklearn_tree",
                        ensemble_size=1,
                        y_true=y_test,
                        y_pred=sklearn_tree_predictions,
                    )
                )
                progress_bar.update(1)

                for ensemble_index, ensemble_size in enumerate(args.ensemble_sizes, start=1):
                    progress_bar.set_postfix(
                        dataset=dataset.name,
                        repeat=f"{repeat + 1}/{args.repeats}",
                        ensemble=f"{ensemble_index}/{len(args.ensemble_sizes)}:{ensemble_size}",
                        refresh=True,
                    )
                    log_status(
                        (
                            f"    Ensemble size {ensemble_index}/"
                            f"{len(args.ensemble_sizes)}: {ensemble_size}"
                        ),
                        verbose=args.verbose,
                        verbose_only=True,
                    )

                    custom_bagging = BaggingClassifier(
                        n_estimators=ensemble_size,
                        estimator_factory=lambda params=tree_parameters: (
                            DecisionTreeClassifier(**params)
                        ),
                        random_state=split_seed,
                    )
                    custom_bagging.fit(X_train, y_train)
                    custom_bagging_predictions = custom_bagging.predict(X_test)

                    sklearn_bagging = SklearnBaggingClassifier(
                        estimator=SklearnDecisionTreeClassifier(
                            criterion="gini",
                            splitter="best",
                            random_state=split_seed,
                            **tree_parameters,
                        ),
                        n_estimators=ensemble_size,
                        bootstrap=True,
                        max_samples=1.0,
                        max_features=1.0,
                        random_state=split_seed,
                    )
                    sklearn_bagging.fit(X_train, y_train)
                    sklearn_bagging_predictions = sklearn_bagging.predict(X_test)

                    raw_rows.append(
                        make_result_row(
                            dataset=dataset.name,
                            repeat=repeat,
                            model="custom_bagging",
                            ensemble_size=ensemble_size,
                            y_true=y_test,
                            y_pred=custom_bagging_predictions,
                        )
                    )
                    raw_rows.append(
                        make_result_row(
                            dataset=dataset.name,
                            repeat=repeat,
                            model="sklearn_bagging",
                            ensemble_size=ensemble_size,
                            y_true=y_test,
                            y_pred=sklearn_bagging_predictions,
                        )
                    )
                    progress_bar.update(1)
    finally:
        progress_bar.close()

    log_status("Writing summary CSV files...", verbose=args.verbose, verbose_only=True)
    summary_rows = summarize_rows(raw_rows)
    write_csv(output_dir / "raw_results.csv", raw_rows)
    write_csv(output_dir / "summary_results.csv", summary_rows)
    log_status("Creating plots...", verbose=args.verbose, verbose_only=True)
    create_plots(summary_rows, output_dir)

    print(f"Wrote raw results to {output_dir / 'raw_results.csv'}")
    print(f"Wrote summary results to {output_dir / 'summary_results.csv'}")
    print(f"Wrote plots to {output_dir}")
    return 0


def make_result_row(
    dataset: str,
    repeat: int,
    model: str,
    ensemble_size: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, str | int | float]:
    """Build one experiment result row with both accuracy and error rate."""

    return {
        "dataset": dataset,
        "repeat": repeat,
        "model": model,
        "ensemble_size": ensemble_size,
        "accuracy": accuracy_score(y_true, y_pred),
        "error_rate": misclassification_rate(y_true, y_pred),
    }


def summarize_rows(
    raw_rows: list[dict[str, str | int | float]]
) -> list[dict[str, str | int | float]]:
    """Average repeated runs into a compact summary table."""

    grouped_metrics: defaultdict[
        tuple[str, str, int], list[tuple[float, float]]
    ] = defaultdict(list)

    for row in raw_rows:
        key = (row["dataset"], row["model"], int(row["ensemble_size"]))
        grouped_metrics[key].append((float(row["accuracy"]), float(row["error_rate"])))

    summary_rows: list[dict[str, str | int | float]] = []
    for (dataset, model, ensemble_size), metrics in sorted(grouped_metrics.items()):
        accuracy_values = np.array([metric[0] for metric in metrics], dtype=float)
        error_values = np.array([metric[1] for metric in metrics], dtype=float)
        summary_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "ensemble_size": ensemble_size,
                "mean_accuracy": float(np.mean(accuracy_values)),
                "std_accuracy": float(np.std(accuracy_values)),
                "mean_error_rate": float(np.mean(error_values)),
                "std_error_rate": float(np.std(error_values)),
            }
        )

    return summary_rows


def write_csv(
    path: Path, rows: list[dict[str, str | int | float]]
) -> None:
    """Write a list of dictionaries to a CSV file."""

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def create_plots(
    summary_rows: list[dict[str, str | int | float]],
    output_dir: Path,
) -> None:
    """Create one line plot per dataset showing performance vs ensemble size."""

    rows_by_dataset: defaultdict[str, list[dict[str, str | int | float]]] = defaultdict(
        list
    )
    for row in summary_rows:
        rows_by_dataset[str(row["dataset"])].append(row)

    for dataset_name, rows in rows_by_dataset.items():
        plt.figure(figsize=(8, 5))

        custom_bagging_rows = sorted(
            [row for row in rows if row["model"] == "custom_bagging"],
            key=lambda row: int(row["ensemble_size"]),
        )
        sklearn_bagging_rows = sorted(
            [row for row in rows if row["model"] == "sklearn_bagging"],
            key=lambda row: int(row["ensemble_size"]),
        )

        if custom_bagging_rows:
            plt.plot(
                [int(row["ensemble_size"]) for row in custom_bagging_rows],
                [float(row["mean_error_rate"]) for row in custom_bagging_rows],
                marker="o",
                label="Custom bagging",
            )
        if sklearn_bagging_rows:
            plt.plot(
                [int(row["ensemble_size"]) for row in sklearn_bagging_rows],
                [float(row["mean_error_rate"]) for row in sklearn_bagging_rows],
                marker="o",
                label="sklearn bagging",
            )

        custom_tree_row = next((row for row in rows if row["model"] == "custom_tree"), None)
        sklearn_tree_row = next((row for row in rows if row["model"] == "sklearn_tree"), None)

        if custom_tree_row is not None:
            plt.axhline(
                y=float(custom_tree_row["mean_error_rate"]),
                linestyle="--",
                label="Custom single tree",
            )
        if sklearn_tree_row is not None:
            plt.axhline(
                y=float(sklearn_tree_row["mean_error_rate"]),
                linestyle=":",
                label="sklearn single tree",
            )

        plt.title(f"Misclassification Rate vs Ensemble Size ({dataset_name})")
        plt.xlabel("Number of bootstrap trees")
        plt.ylabel("Misclassification rate")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / f"{dataset_name}_error_rate.png", dpi=150)
        plt.close()


def main() -> int:
    """Command-line entry point used by both the wrapper script and main.py."""

    args = parse_args()
    return run_classification_experiments(args)
