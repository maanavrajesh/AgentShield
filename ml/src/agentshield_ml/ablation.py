"""Ablation report: what does the model actually contribute?

Four configurations are trained and scored on one shared stratified split, so
the numbers are directly comparable:

============================  ==========================================
``heuristic_rule_baseline``   three hand-written rules, no learning
``primary_leak_free``         the ten non-derived columns (what we serve)
``minus_permission_match``    drops the two hardest leaks, keeps the scores
``full_features_upper_bound`` every column, leaks included (not servable)
============================  ==========================================

The preprocessor is fitted on the training rows only for every configuration.
That is stricter than the shipped pipeline (which fits on all rows) and makes
the comparison honest.

Run with ``python -m agentshield_ml.ablation``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from agentshield_ml.baselines import (
    RULE_BASELINE_DESCRIPTION,
    rule_baseline_components,
    rule_baseline_predictions,
)
from agentshield_ml.features import (
    DEFAULT_INGESTION_METADATA_PATH,
    DEFAULT_INPUT_PATH,
    LEAKY_DERIVED_FEATURES,
    SecurityFeaturePreprocessor,
    load_processed_dataset,
    resolve_target_column,
)
from agentshield_ml.provenance import git_sha, sha256_file, sklearn_version, utc_now_iso
from agentshield_ml.train import DEFAULT_MODEL_DIR, high_risk_binary_labels, random_forest

DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50

#: (name, dropped columns, description) for each learned configuration.
ABLATION_CONFIGS: list[tuple[str, list[str], str]] = [
    (
        "primary_leak_free",
        list(LEAKY_DERIVED_FEATURES),
        "Ten non-derived columns. This is the configuration that gets served.",
    ),
    (
        "minus_permission_match_and_human_approval",
        ["permission_match", "human_approval_required"],
        "Drops the two columns that most directly encode the decision; keeps the two derived risk scores.",
    ),
    (
        "full_features_upper_bound",
        [],
        "Every column, leaks included. Not servable - reported as the ceiling the leak buys.",
    ),
]


def binary_metrics(y_true: pd.Series, predictions: pd.Series, probabilities: pd.Series | None) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": None,
    }
    if probabilities is not None and y_true.nunique(dropna=True) == 2 and probabilities.nunique(dropna=True) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return metrics


def run_ablation(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_MODEL_DIR,
    target: str | None = None,
    metadata_path: str | Path = DEFAULT_INGESTION_METADATA_PATH,
    random_state: int = DEFAULT_RANDOM_STATE,
    test_size: float = DEFAULT_TEST_SIZE,
    n_estimators: int = 300,
    verbose: bool = True,
) -> dict[str, Any]:
    frame = load_processed_dataset(input_path)
    target_column = resolve_target_column(frame, target=target, metadata_path=metadata_path)
    labels, label_mapping = high_risk_binary_labels(frame[target_column])

    train_index, test_index = train_test_split(
        frame.index,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    y_train = labels.loc[train_index]
    y_test = labels.loc[test_index]

    results: list[dict[str, Any]] = []

    # 0. Majority class. If a configuration cannot beat this, it is not
    #    predicting anything - it is reproducing the class balance.
    majority_class = int(y_train.mode().iloc[0])
    majority_predictions = pd.Series(majority_class, index=test_index)
    results.append(
        {
            "configuration": "majority_class_baseline",
            "kind": "constant",
            "description": f"Always predicts the training-set majority class ({majority_class}). The floor any model must clear.",
            "feature_count": 0,
            "dropped_columns": [],
            "metrics": binary_metrics(y_test, majority_predictions, None),
        }
    )

    # 1. Non-learned rule baseline, scored on the same held-out rows.
    rule_predictions = rule_baseline_predictions(frame.loc[test_index])
    rule_row = {
        "configuration": "heuristic_rule_baseline",
        "kind": "rules",
        "description": RULE_BASELINE_DESCRIPTION,
        "feature_count": len(set(LEAKY_DERIVED_FEATURES) & set(frame.columns)),
        "dropped_columns": [],
        "metrics": binary_metrics(y_test, rule_predictions, None),
        "rule_firing_rates": rule_baseline_components(frame.loc[test_index]),
    }
    results.append(rule_row)

    # 2. Learned configurations over the same split.
    for name, dropped, description in ABLATION_CONFIGS:
        drop_columns = [column for column in dropped if column in frame.columns]
        features = frame.drop(columns=[target_column, *drop_columns])

        preprocessor = SecurityFeaturePreprocessor()
        x_train = preprocessor.fit_transform(features.loc[train_index], y_train)
        x_test = preprocessor.transform(features.loc[test_index])
        feature_names = preprocessor.get_feature_names_out()

        model = random_forest(random_state=random_state, n_estimators=n_estimators)
        model.fit(pd.DataFrame(x_train, columns=feature_names), y_train)
        test_frame = pd.DataFrame(x_test, columns=feature_names, index=test_index)
        probabilities = pd.Series(model.predict_proba(test_frame)[:, 1], index=test_index)
        predictions = (probabilities >= DEFAULT_THRESHOLD).astype(int)

        results.append(
            {
                "configuration": name,
                "kind": "random_forest",
                "description": description,
                "feature_count": int(len(feature_names)),
                "input_column_count": int(features.shape[1]),
                "dropped_columns": drop_columns,
                "metrics": binary_metrics(y_test, predictions, probabilities),
            }
        )

    report = {
        "generated_at": utc_now_iso(),
        "git_sha": git_sha(),
        "sklearn_version": sklearn_version(),
        "input_path": str(Path(input_path)),
        "input_sha256": sha256_file(input_path),
        "target_column": target_column,
        "label_mapping": label_mapping,
        "protocol": {
            "split": f"single stratified hold-out, test_size={test_size}",
            "random_state": random_state,
            "decision_threshold": DEFAULT_THRESHOLD,
            "estimator": f"RandomForestClassifier(n_estimators={n_estimators}, min_samples_leaf=2, class_weight='balanced_subsample')",
            "preprocessor_fit": "training rows only",
        },
        "row_counts": {"train": int(len(train_index)), "test": int(len(test_index))},
        "leaky_derived_features": list(LEAKY_DERIVED_FEATURES),
        "results": results,
        "findings": build_findings(results),
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "ablation_report.json"
    markdown_path = destination / "ablation_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")

    if verbose:
        print(render_markdown(report))
        print(f"\nWrote {json_path}")
        print(f"Wrote {markdown_path}")
    return report


def metric_for(results: list[dict[str, Any]], configuration: str, metric: str) -> float | None:
    for row in results:
        if row["configuration"] == configuration:
            return row["metrics"].get(metric)
    return None


def build_findings(results: list[dict[str, Any]]) -> dict[str, Any]:
    full = metric_for(results, "full_features_upper_bound", "accuracy")
    primary = metric_for(results, "primary_leak_free", "accuracy")
    rules = metric_for(results, "heuristic_rule_baseline", "accuracy")

    majority = metric_for(results, "majority_class_baseline", "accuracy")

    findings: dict[str, Any] = {}
    if full is not None and primary is not None:
        findings["leak_accuracy_gap"] = round(full - primary, 6)
    if full is not None and rules is not None:
        findings["rules_vs_full_accuracy_gap"] = round(full - rules, 6)
    if rules is not None and primary is not None:
        findings["rules_vs_primary_accuracy_gap"] = round(rules - primary, 6)
    if majority is not None and primary is not None:
        findings["primary_vs_majority_accuracy_gap"] = round(primary - majority, 6)
        findings["primary_beats_majority_class"] = bool(primary > majority)
    findings["interpretation"] = (
        "The full-feature model's headline accuracy is bought almost entirely by columns that are "
        "consequences of the access decision. A three-rule list over those same columns reaches "
        "nearly the same number without any learning, and the leak-free model - the only one that "
        "can honestly be served - is materially worse. Treat the leak-free number as the real one, "
        "and read it against the majority-class row rather than against the leaky one: on this "
        "dataset the honest model's advantage over always answering 'high risk' is small. ROC-AUC "
        "is the more informative column for the leak-free model, because it does not depend on "
        "where the decision threshold sits."
    )
    return findings


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# AgentShield Ablation Report",
        "",
        f"Generated: `{report['generated_at']}` | git `{report['git_sha'][:12]}` | scikit-learn `{report['sklearn_version']}`",
        "",
        "## Protocol",
        "",
        f"- Target column: `{report['target_column']}`",
        f"- Split: {report['protocol']['split']}, `random_state={report['protocol']['random_state']}`",
        f"- Estimator: `{report['protocol']['estimator']}`",
        f"- Decision threshold: {report['protocol']['decision_threshold']}",
        f"- Preprocessor fitted on: {report['protocol']['preprocessor_fit']}",
        f"- Rows: {report['row_counts']['train']} train / {report['row_counts']['test']} test",
        f"- Leaky derived columns: {', '.join(f'`{name}`' for name in report['leaky_derived_features'])}",
        "",
        "## Results",
        "",
        "| configuration | features | accuracy | precision | recall | F1 | ROC-AUC |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in report["results"]:
        metrics = row["metrics"]
        auc = "n/a" if metrics["roc_auc"] is None else f"{metrics['roc_auc']:.4f}"
        lines.append(
            f"| `{row['configuration']}` | {row['feature_count']} | {metrics['accuracy']:.4f} | "
            f"{metrics['precision']:.4f} | {metrics['recall']:.4f} | {metrics['f1']:.4f} | {auc} |"
        )

    lines.extend(["", "## What each configuration is", ""])
    for row in report["results"]:
        lines.append(f"- **`{row['configuration']}`** - {row['description']}")

    findings = report["findings"]
    lines.extend(["", "## Findings", ""])
    if "leak_accuracy_gap" in findings:
        lines.append(
            f"- Removing the four derived columns costs **{findings['leak_accuracy_gap']:.4f} accuracy** "
            "(full-feature model minus leak-free model)."
        )
    if "rules_vs_full_accuracy_gap" in findings:
        lines.append(
            f"- The three-rule baseline lands **{findings['rules_vs_full_accuracy_gap']:.4f} accuracy** "
            "below the full-feature model, with no learning at all."
        )
    if "rules_vs_primary_accuracy_gap" in findings:
        lines.append(
            f"- The rule baseline beats the leak-free model by **{findings['rules_vs_primary_accuracy_gap']:.4f} accuracy** "
            "- but only because it reads columns that encode the answer."
        )
    if "primary_vs_majority_accuracy_gap" in findings:
        verdict = "clears" if findings.get("primary_beats_majority_class") else "does **not** clear"
        lines.append(
            f"- The leak-free model {verdict} the majority-class floor, by "
            f"**{findings['primary_vs_majority_accuracy_gap']:+.4f} accuracy**. Its ROC-AUC is the "
            "threshold-independent evidence that it is ranking risk rather than echoing the class balance."
        )
    lines.extend(["", findings["interpretation"], ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the AgentShield leakage ablation report.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--target", help="Explicit target column override.")
    parser.add_argument("--metadata", type=Path, default=DEFAULT_INGESTION_METADATA_PATH)
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--n-estimators", type=int, default=300)
    args = parser.parse_args()

    run_ablation(
        input_path=args.input,
        output_dir=args.output_dir,
        target=args.target,
        metadata_path=args.metadata,
        random_state=args.random_state,
        test_size=args.test_size,
        n_estimators=args.n_estimators,
    )


if __name__ == "__main__":
    main()
