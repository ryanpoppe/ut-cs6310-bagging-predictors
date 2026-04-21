# Bagging Predictors Project

This repository contains a teaching-oriented implementation of a small
classification tree and a bagging ensemble built on top of it for the CS 6310
course project.

The implementation follows the central idea from:

- Breiman, Leo. *Bagging Predictors*. Machine Learning, 24, 123-140, 1996.
- Local paper copy: `course_materials/bagging.pdf`

## Project Goal

Breiman's bagging method trains many versions of the same unstable predictor on
bootstrap replicates of the training data and then aggregates their predictions.
For classification, the paper uses plurality vote; for regression, it uses
averaging.

This repository currently implements the classification side first:

- a custom CART-style `DecisionTreeClassifier`
- a custom `BaggingClassifier` that trains one tree per bootstrap sample
- an experiment script that compares the custom implementation against
  `scikit-learn`

## Dataset Choice

The default experiments use built-in `scikit-learn` datasets:

- `breast_cancer`
- `wine`

`iris` is also supported as a smoke-test dataset.

These defaults were chosen so the project is easy to reproduce without a manual
download step. If you stay with the default datasets, you do **not** need to
download anything.

## Repository Layout

- `bagging_predictors/tree.py`: from-scratch classification tree
- `bagging_predictors/bagging.py`: bagging ensemble with bootstrap sampling and
  plurality vote
- `bagging_predictors/data.py`: dataset loading and splitting helpers
- `bagging_predictors/metrics.py`: simple evaluation metrics
- `bagging_predictors/experiments.py`: experiment pipeline and artifact writing
- `experiments/run_classification.py`: thin wrapper script for the main
  experiment runner
- `main.py`: shortcut entry point

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

Or install the project in editable mode with `pip`:

```bash
pip install -e .
```

## Running Experiments

Run the default experiment suite:

```bash
uv run python main.py
```

or:

```bash
uv run python experiments/run_classification.py
```

or through the installed project command:

```bash
uv run bagging-project
```

This evaluates:

- the custom single tree
- the custom bagging implementation
- an sklearn single-tree baseline
- an sklearn bagging baseline

During long runs, `uv run bagging-project` now shows a `tqdm` progress bar so
you can see forward progress through datasets, repeats, and ensemble sizes.
Use `--verbose` if you also want supplemental text status messages.

Artifacts are written to `results/classification/`:

- `raw_results.csv`
- `summary_results.csv`
- one plot per dataset showing error rate vs ensemble size

## Example Commands

Run the default datasets with 5 repeated splits:

```bash
uv run python experiments/run_classification.py
```

Run through the installed CLI with the default progress bar:

```bash
uv run bagging-project
```

Include `iris` as a debugging/smoke-test dataset:

```bash
uv run python experiments/run_classification.py --datasets breast_cancer wine iris
```

Use a smaller quick-debug run:

```bash
uv run python experiments/run_classification.py --ensemble-sizes 1 10 25 --repeats 2
```

Show the progress bar plus extra status messages:

```bash
uv run bagging-project --verbose
```

## Experimental Protocol

The current comparison protocol is:

1. Load a public dataset.
2. Create repeated stratified train/test splits.
3. Fit a single custom tree.
4. Fit bagged ensembles with multiple numbers of bootstrap trees.
5. Fit comparable `scikit-learn` baselines on the same splits.
6. Report both accuracy and misclassification rate.

This is meant to test the paper's qualitative claim that bagging tends to help
unstable learners such as trees and that the benefit eventually saturates as
the ensemble gets larger.

## Notes on Scope

This first implementation intentionally keeps the tree learner simple:

- numeric features only
- binary splits
- Gini impurity
- stopping via depth and minimum sample thresholds
- no pruning
- no surrogate splits
- no special categorical split handling

That keeps the core algorithm visible in the code, which is important for the
course requirement that the main method be implemented by the student rather
than delegated to a prebuilt library implementation.
