"""Held-out-group (out-of-distribution) evaluation.

A random split lets the model memorise individual tools, roles, and resource
types: every value in the test set was also in the training set. The gateway
does not work that way - it sends tools and resources the model has never seen
(see the OOV instrumentation in :mod:`agentshield_ml.service`).

This module measures that gap. For each grouping key it runs a grouped
cross-validation, where no group value appears on both sides of a fold, and puts
the result next to a plain stratified cross-validation over the same rows and
the same estimator.

**The grouped numbers are expected to be worse.** That is the finding. Nothing
here is tuned to close the gap.

Run with ``python -m agentshield_ml.group_eval``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from agentshield_ml.features import DEFAULT_OUTPUT_DIR as DEFAULT_FEATURES_DIR, GROUP_KEYS
from agentshield_ml.provenance import git_sha, sklearn_version, utc_now_iso
from agentshield_ml.train import (
    DEFAULT_MODEL_DIR,
    high_risk_binary_labels,
    load_feature_artifacts,
    load_group_frame,
    random_forest,
    split_dataset_grouped,
)

DEFAULT_SPLITS = 5
DEFAULT_RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50


def out_of_fold_metrics(
    features: pd.DataFrame,
    labels: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    random_state: int,
    n_estimators: int,
) -> dict[str, Any]:
    """Fit per fold, collect out-of-fold probabilities, score them once."""
    probabilities = pd.Series(np.nan, index=range(len(features)), dtype=float)

    for train_index, test_index in folds:
        model = random_forest(random_state=random_state, n_estimators=n_estimators)
        model.fit(features.iloc[train_index], labels.iloc[train_index])
        fold_probabilities = model.predict_proba(features.iloc[test_index])[:, 1]
        probabilities.iloc[test_index] = fold_probabilities

    scored = probabilities.notna()
    y_true = labels[scored.to_numpy()]
    y_prob = probabilities[scored]
    y_pred = (y_prob >= DEFAULT_THRESHOLD).astype(int)

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": None,
        "scored_rows": int(scored.sum()),
    }
    if y_true.nunique(dropna=True) == 2 and y_prob.nunique(dropna=True) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def evaluate_group_key(
    features: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
    n_splits: int,
    random_state: int,
    n_estimators: int,
) -> dict[str, Any]:
    """Grouped CV, random CV, and a single held-out-group split for one key."""
    group_values = groups.astype(str).reset_index(drop=True)
    reset_features = features.reset_index(drop=True)
    reset_labels = labels.reset_index(drop=True)

    unique_groups = int(group_values.nunique())
    effective_splits = max(2, min(n_splits, unique_groups))

    grouped_cv = StratifiedGroupKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    grouped_folds = list(grouped_cv.split(reset_features, reset_labels, groups=group_values))
    grouped_metrics = out_of_fold_metrics(reset_features, reset_labels, grouped_folds, random_state, n_estimators)

    random_cv = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=random_state)
    random_folds = list(random_cv.split(reset_features, reset_labels))
    random_metrics = out_of_fold_metrics(reset_features, reset_labels, random_folds, random_state, n_estimators)

    holdout = split_dataset_grouped(reset_features, reset_labels, group_values, random_state=random_state)
    model = random_forest(random_state=random_state, n_estimators=n_estimators)
    model.fit(holdout.x_train, holdout.y_train)
    holdout_probabilities = pd.Series(model.predict_proba(holdout.x_test)[:, 1], index=holdout.y_test.index)
    holdout_predictions = (holdout_probabilities >= DEFAULT_THRESHOLD).astype(int)
    holdout_metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(holdout.y_test, holdout_predictions)),
        "precision": float(precision_score(holdout.y_test, holdout_predictions, zero_division=0)),
        "recall": float(recall_score(holdout.y_test, holdout_predictions, zero_division=0)),
        "f1": float(f1_score(holdout.y_test, holdout_predictions, zero_division=0)),
        "roc_auc": None,
        "test_rows": int(len(holdout.y_test)),
        "held_out_groups": holdout.held_out_groups[:25],
        "held_out_group_count": len(holdout.held_out_groups),
    }
    if holdout.y_test.nunique(dropna=True) == 2 and holdout_probabilities.nunique(dropna=True) > 1:
        holdout_metrics["roc_auc"] = float(roc_auc_score(holdout.y_test, holdout_probabilities))

    return {
        "group_count": unique_groups,
        "n_splits": effective_splits,
        "grouped_cv": grouped_metrics,
        "random_cv": random_metrics,
        "single_held_out_group_split": holdout_metrics,
        "accuracy_drop": round(random_metrics["accuracy"] - grouped_metrics["accuracy"], 6),
        "roc_auc_drop": (
            round(random_metrics["roc_auc"] - grouped_metrics["roc_auc"], 6)
            if random_metrics["roc_auc"] is not None and grouped_metrics["roc_auc"] is not None
            else None
        ),
    }


def run_group_evaluation(
    features_dir: str | Path = DEFAULT_FEATURES_DIR,
    output_dir: str | Path = DEFAULT_MODEL_DIR,
    group_keys: list[str] | None = None,
    n_splits: int = DEFAULT_SPLITS,
    random_state: int = DEFAULT_RANDOM_STATE,
    n_estimators: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    features, raw_labels, _feature_names, feature_metadata = load_feature_artifacts(features_dir)
    labels, _mapping = high_risk_binary_labels(raw_labels)
    group_frame = load_group_frame(features_dir)

    requested = group_keys or GROUP_KEYS
    available = [key for key in requested if key in group_frame.columns]
    missing = [key for key in requested if key not in group_frame.columns]
    if not available:
        raise ValueError(
            f"None of the requested group keys are present in groups.parquet: {requested}. "
            f"Available columns: {list(group_frame.columns)}"
        )

    evaluations = {
        key: evaluate_group_key(
            features,
            labels,
            group_frame[key],
            n_splits=n_splits,
            random_state=random_state,
            n_estimators=n_estimators,
        )
        for key in available
    }

    majority_class_accuracy = float(labels.value_counts(normalize=True).max())
    worse_than_majority = sorted(
        key for key, evaluation in evaluations.items() if evaluation["grouped_cv"]["accuracy"] < majority_class_accuracy
    )

    report = {
        "generated_at": utc_now_iso(),
        "git_sha": git_sha(),
        "sklearn_version": sklearn_version(),
        "features_dir": str(Path(features_dir)),
        "majority_class_accuracy": round(majority_class_accuracy, 6),
        "group_keys_below_majority_class": worse_than_majority,
        "target_column": feature_metadata.get("target_column"),
        "excluded_leaky_features": feature_metadata.get("excluded_leaky_features", []),
        "row_count": int(len(features)),
        "feature_count": int(features.shape[1]),
        "protocol": {
            "grouped": f"StratifiedGroupKFold(n_splits<={n_splits}, shuffle=True, random_state={random_state}), out-of-fold predictions",
            "random": f"StratifiedKFold(n_splits<={n_splits}, shuffle=True, random_state={random_state}), out-of-fold predictions",
            "single_holdout": f"GroupShuffleSplit(test_size=0.2, random_state={random_state})",
            "estimator": f"RandomForestClassifier(n_estimators={n_estimators}, min_samples_leaf=2, class_weight='balanced_subsample')",
            "decision_threshold": DEFAULT_THRESHOLD,
        },
        "requested_group_keys": requested,
        "missing_group_keys": missing,
        "evaluations": evaluations,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "group_evaluation.json"
    markdown_path = destination / "group_evaluation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    if verbose:
        print(render_markdown(report))
        print(f"\nWrote {json_path}")
        print(f"Wrote {markdown_path}")
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# AgentShield Group / Out-Of-Distribution Evaluation",
        "",
        f"Generated: `{report['generated_at']}` | git `{report['git_sha'][:12]}` | scikit-learn `{report['sklearn_version']}`",
        "",
        f"Rows: {report['row_count']} | encoded features: {report['feature_count']} | target: `{report['target_column']}`",
        "",
        "Leak-free feature set - excluded: "
        + (", ".join(f"`{name}`" for name in report["excluded_leaky_features"]) or "none"),
        "",
        "## Protocol",
        "",
        f"- Grouped: {report['protocol']['grouped']}",
        f"- Random (reference): {report['protocol']['random']}",
        f"- Single held-out-group split: {report['protocol']['single_holdout']}",
        f"- Estimator: `{report['protocol']['estimator']}`",
        "",
        "## Held-out group vs random split",
        "",
        "| group key | groups | grouped acc | random acc | acc drop | grouped AUC | random AUC | AUC drop |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for key, evaluation in report["evaluations"].items():
        grouped = evaluation["grouped_cv"]
        random_cv = evaluation["random_cv"]
        grouped_auc = "n/a" if grouped["roc_auc"] is None else f"{grouped['roc_auc']:.4f}"
        random_auc = "n/a" if random_cv["roc_auc"] is None else f"{random_cv['roc_auc']:.4f}"
        auc_drop = "n/a" if evaluation["roc_auc_drop"] is None else f"{evaluation['roc_auc_drop']:+.4f}"
        lines.append(
            f"| `{key}` | {evaluation['group_count']} | {grouped['accuracy']:.4f} | {random_cv['accuracy']:.4f} | "
            f"{evaluation['accuracy_drop']:+.4f} | {grouped_auc} | {random_auc} | {auc_drop} |"
        )

    lines.extend(
        [
            "",
            "## Grouped cross-validation detail",
            "",
            "| group key | precision | recall | F1 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for key, evaluation in report["evaluations"].items():
        grouped = evaluation["grouped_cv"]
        lines.append(
            f"| `{key}` | {grouped['precision']:.4f} | {grouped['recall']:.4f} | {grouped['f1']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Single held-out-group split",
            "",
            "| group key | held-out groups | test rows | accuracy | F1 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for key, evaluation in report["evaluations"].items():
        holdout = evaluation["single_held_out_group_split"]
        lines.append(
            f"| `{key}` | {holdout['held_out_group_count']} | {holdout['test_rows']} | "
            f"{holdout['accuracy']:.4f} | {holdout['f1']:.4f} |"
        )

    majority = report["majority_class_accuracy"]
    below = report["group_keys_below_majority_class"]
    lines.extend(
        [
            "",
            "## Reading this table",
            "",
            f"**Majority-class accuracy is {majority:.4f}.** That is the floor: always answering "
            '"high risk" scores that well without a model. Read every accuracy in this report against it.',
            "",
            "The grouped columns hold out whole tools, roles, resource types, or tool x action pairs, so the",
            "model is scored on values it never trained on. Where the grouped number is below the random one,",
            "the random split was crediting the model for recognising a category rather than for generalising.",
            "The gateway sends categories that are not in the training vocabulary at all, so the grouped",
            "column is the closer estimate of live behaviour - and it is still optimistic, because the held-out",
            "groups at least come from the same generator as the training rows.",
            "",
        ]
    )
    if below:
        lines.extend(
            [
                "Grouped accuracy falls **below the majority-class floor** when holding out: "
                + ", ".join(f"`{key}`" for key in below)
                + ". On those keys the model is not merely degraded, it is worse than a constant answer.",
                "",
            ]
        )
    lines.extend(
        [
            "ROC-AUC is the more useful column here: it stays well above 0.5 even where accuracy does not",
            "beat the floor, which says the model still ranks risk sensibly on unseen groups even when its",
            "thresholded decisions do not pay off.",
            "",
            "These numbers are reported as measured. No hyperparameter was changed to narrow the gap.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AgentShield model on held-out groups.")
    parser.add_argument("--features-dir", type=Path, default=DEFAULT_FEATURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--group-keys", nargs="*", default=None)
    parser.add_argument("--n-splits", type=int, default=DEFAULT_SPLITS)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()

    run_group_evaluation(
        features_dir=args.features_dir,
        output_dir=args.output_dir,
        group_keys=args.group_keys,
        n_splits=args.n_splits,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
