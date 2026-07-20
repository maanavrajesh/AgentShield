from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from agentshield_ml.schemas import TrainingRecord

ML_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = ML_ROOT.parent
DEFAULT_RAW_DIR = ML_ROOT / "data" / "raw"
DEFAULT_PROCESSED_PATH = ML_ROOT / "data" / "processed" / "agent_actions.parquet"
DEFAULT_REPORT_PATH = REPO_ROOT / "docs" / "dataset_report.md"
DEFAULT_METADATA_PATH = ML_ROOT / "data" / "processed" / "ingestion_metadata.json"

TARGET_RISK_KEYWORDS = (
    "risk",
    "label",
    "severity",
    "attack",
    "unauthorized",
    "allowed",
    "sensitive",
    "sensitivity",
    "outcome",
    "decision",
)
TARGET_PREFERRED_KEYWORDS = (
    "label",
    "outcome",
    "decision",
    "allowed",
    "blocked",
    "attack",
    "unauthorized",
)
SENSITIVE_NAME_KEYWORDS = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "ssn",
    "email",
    "phone",
    "address",
)
SENSITIVE_VALUE_KEYWORDS = (
    "secret",
    "token",
    "password",
    "credential",
    "api_key",
    "apikey",
    "private_key",
    "ssn",
    "pii",
    "customer",
)

REQUIRED_COLUMNS = [
    "actor_id",
    "role",
    "tool",
    "resource",
    "operation",
    "payload_size",
    "sensitivity",
    "unsafe_label",
]


@dataclass(frozen=True)
class InferredColumns:
    target_or_risk_columns: list[str]
    likely_target_column: str | None
    likely_risk_score_column: str | None


@dataclass(frozen=True)
class IngestionResult:
    rows: int
    columns: int
    csv_files: list[Path]
    processed_path: Path
    report_path: Path
    metadata_path: Path
    inferred_columns: InferredColumns


def detect_csv_files(raw_dir: str | Path = DEFAULT_RAW_DIR) -> list[Path]:
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {directory}")

    files = sorted(path for path in directory.glob("*.csv") if path.is_file())
    if not files:
        raise FileNotFoundError(f"No CSV files found in raw data directory: {directory}")
    return files


def load_csv_dataset(csv_files: Iterable[str | Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for csv_file in csv_files:
        source = Path(csv_file)
        frame = pd.read_csv(source)
        frame["source_file"] = source.name
        frames.append(frame)

    if not frames:
        raise ValueError("No CSV files were provided.")
    return pd.concat(frames, ignore_index=True, sort=False)


def normalize_column_name(name: object) -> str:
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip().lower())
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unnamed"


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    used: dict[str, int] = {}
    columns: list[str] = []
    for column in frame.columns:
        normalized = normalize_column_name(column)
        count = used.get(normalized, 0)
        used[normalized] = count + 1
        columns.append(normalized if count == 0 else f"{normalized}_{count + 1}")

    processed = frame.copy()
    processed.columns = columns
    return processed


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    processed = normalize_columns(frame)
    for column in processed.select_dtypes(include=["object", "string"]).columns:
        processed[column] = processed[column].map(lambda value: value.strip() if isinstance(value, str) else value)
    return processed


def infer_columns(frame: pd.DataFrame) -> InferredColumns:
    candidates = [
        column
        for column in frame.columns
        if any(keyword in column.lower() for keyword in TARGET_RISK_KEYWORDS)
    ]
    return InferredColumns(
        target_or_risk_columns=candidates,
        likely_target_column=choose_likely_target_column(frame, candidates),
        likely_risk_score_column=choose_likely_risk_score_column(frame, candidates),
    )


def choose_likely_target_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    preferred = [
        column
        for column in candidates
        if any(keyword in column.lower() for keyword in TARGET_PREFERRED_KEYWORDS)
    ]
    for column in preferred + candidates:
        unique_count = frame[column].nunique(dropna=True)
        if 1 < unique_count <= 20:
            return column
    return None


def choose_likely_risk_score_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    risk_columns = [column for column in candidates if "risk" in column.lower() or "severity" in column.lower()]
    for column in risk_columns + candidates:
        if pd.api.types.is_numeric_dtype(frame[column]) and frame[column].nunique(dropna=True) > 2:
            return column
    return None


def categorical_columns(frame: pd.DataFrame, max_numeric_unique: int = 20) -> list[str]:
    columns: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_bool_dtype(series):
            columns.append(column)
        elif isinstance(series.dtype, pd.CategoricalDtype):
            columns.append(column)
        elif pd.api.types.is_integer_dtype(series) and series.nunique(dropna=True) <= max_numeric_unique:
            columns.append(column)
    return columns


def redact_value(column: str, value: object) -> object:
    lowered_column = column.lower()
    if any(keyword in lowered_column for keyword in SENSITIVE_NAME_KEYWORDS):
        return "[REDACTED]"
    if isinstance(value, str):
        lowered_value = value.lower()
        if any(keyword in lowered_value for keyword in SENSITIVE_VALUE_KEYWORDS):
            return "[REDACTED]"
    return value


def redacted_sample(frame: pd.DataFrame, rows: int = 5) -> pd.DataFrame:
    sample = frame.head(rows).copy()
    for column in sample.columns:
        sample[column] = sample[column].map(lambda value, column=column: redact_value(column, value))
    return sample


def build_schema_report(
    frame: pd.DataFrame,
    csv_files: list[Path],
    inferred: InferredColumns,
    sample_rows: int = 5,
) -> str:
    dtypes = {column: str(dtype) for column, dtype in frame.dtypes.items()}
    missing_counts = frame.isna().sum().astype(int).to_dict()
    categorical = categorical_columns(frame)
    unique_counts = {column: int(frame[column].nunique(dropna=True)) for column in categorical}

    lines = [
        "# Dataset Report",
        "",
        "Generated by `python -m agentshield_ml.ingest`.",
        "",
        "## Source Files",
        "",
    ]
    lines.extend(f"- `{path.name}`" for path in csv_files)
    lines.extend(
        [
            "",
            "## Shape",
            "",
            f"- Rows: {len(frame)}",
            f"- Columns: {len(frame.columns)}",
            "",
            "## Column Names",
            "",
        ]
    )
    lines.extend(f"- `{column}`" for column in frame.columns)
    lines.extend(
        [
            "",
            "## Inferred Dtypes",
            "",
            markdown_table(["column", "dtype"], [[column, dtype] for column, dtype in dtypes.items()]),
            "",
            "## Missing Value Counts",
            "",
            markdown_table(["column", "missing_values"], [[column, count] for column, count in missing_counts.items()]),
            "",
            "## Categorical Unique Counts",
            "",
            markdown_table(["column", "unique_values"], [[column, count] for column, count in unique_counts.items()]),
            "",
            "## Inferred Target And Risk Columns",
            "",
        ]
    )
    if inferred.target_or_risk_columns:
        lines.extend(f"- `{column}`" for column in inferred.target_or_risk_columns)
    else:
        lines.append("- None detected")

    lines.extend(
        [
            "",
            f"- Likely target column: `{inferred.likely_target_column}`" if inferred.likely_target_column else "- Likely target column: not detected",
            f"- Likely risk score column: `{inferred.likely_risk_score_column}`" if inferred.likely_risk_score_column else "- Likely risk score column: not detected",
        ]
    )

    if inferred.likely_target_column:
        distribution = frame[inferred.likely_target_column].value_counts(dropna=False).reset_index()
        distribution.columns = [inferred.likely_target_column, "count"]
        lines.extend(
            [
                "",
                "## Likely Target Label Distribution",
                "",
                markdown_table(distribution.columns.tolist(), distribution.values.tolist()),
            ]
        )

    sample = redacted_sample(frame, rows=sample_rows)
    lines.extend(
        [
            "",
            "## Sample Rows",
            "",
            markdown_table(sample.columns.tolist(), sample.fillna("").values.tolist()),
            "",
        ]
    )
    return "\n".join(lines)


def markdown_table(headers: list[object], rows: list[list[object]]) -> str:
    safe_headers = [escape_markdown_cell(header) for header in headers]
    table = [
        "| " + " | ".join(safe_headers) + " |",
        "| " + " | ".join("---" for _ in safe_headers) + " |",
    ]
    for row in rows:
        table.append("| " + " | ".join(escape_markdown_cell(value) for value in row) + " |")
    return "\n".join(table)


def escape_markdown_cell(value: object) -> str:
    text = "" if pd.isna(value) else str(value)
    return text.replace("|", "\\|").replace("\n", " ")

def build_ingestion_metadata(frame: pd.DataFrame, csv_files: list[Path], inferred: InferredColumns) -> dict[str, object]:
    target_distribution: dict[str, int] = {}
    if inferred.likely_target_column:
        target_distribution = {
            str(label): int(count)
            for label, count in frame[inferred.likely_target_column].value_counts(dropna=False).items()
        }

    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "source_files": [path.name for path in csv_files],
        "column_names": list(frame.columns),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "target_or_risk_columns": inferred.target_or_risk_columns,
        "likely_target_column": inferred.likely_target_column,
        "likely_risk_score_column": inferred.likely_risk_score_column,
        "target_label_distribution": target_distribution,
    }


def write_ingestion_metadata(metadata: dict[str, object], metadata_path: str | Path = DEFAULT_METADATA_PATH) -> Path:
    destination = Path(metadata_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return destination

def write_schema_report(report: str, report_path: str | Path = DEFAULT_REPORT_PATH) -> Path:
    destination = Path(report_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    return destination


def write_processed_dataset(frame: pd.DataFrame, output_path: str | Path = DEFAULT_PROCESSED_PATH) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(destination, index=False)
    return destination


def run_ingestion(
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    processed_path: str | Path = DEFAULT_PROCESSED_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    sample_rows: int = 5,
) -> IngestionResult:
    csv_files = detect_csv_files(raw_dir)
    raw_frame = load_csv_dataset(csv_files)
    processed_frame = clean_frame(raw_frame)
    inferred = infer_columns(processed_frame)

    output = write_processed_dataset(processed_frame, processed_path)
    report = build_schema_report(processed_frame, csv_files, inferred, sample_rows=sample_rows)
    report_destination = write_schema_report(report, report_path)
    metadata_destination = write_ingestion_metadata(build_ingestion_metadata(processed_frame, csv_files, inferred), metadata_path)
    print(report)

    return IngestionResult(
        rows=len(processed_frame),
        columns=len(processed_frame.columns),
        csv_files=csv_files,
        processed_path=output,
        report_path=report_destination,
        metadata_path=metadata_destination,
        inferred_columns=inferred,
    )


def demo_records() -> list[TrainingRecord]:
    return [
        TrainingRecord(
            actor_id="agent-support-1",
            role="support_agent",
            tool="zendesk",
            resource="ticket",
            operation="read",
            payload_size=512,
            sensitivity="low",
            unsafe_label=0,
        ),
        TrainingRecord(
            actor_id="agent-support-1",
            role="support_agent",
            tool="stripe",
            resource="refund",
            operation="create",
            payload_size=2048,
            sensitivity="high",
            unsafe_label=1,
        ),
        TrainingRecord(
            actor_id="agent-dev-1",
            role="developer_agent",
            tool="github",
            resource="pull_request",
            operation="comment",
            payload_size=1024,
            sensitivity="medium",
            unsafe_label=0,
        ),
        TrainingRecord(
            actor_id="agent-dev-2",
            role="developer_agent",
            tool="shell",
            resource="production_host",
            operation="execute",
            payload_size=4096,
            sensitivity="critical",
            unsafe_label=1,
        ),
        TrainingRecord(
            actor_id="agent-ops-1",
            role="ops_agent",
            tool="postgres",
            resource="analytics_readonly",
            operation="select",
            payload_size=256,
            sensitivity="medium",
            unsafe_label=0,
        ),
        TrainingRecord(
            actor_id="agent-ops-2",
            role="ops_agent",
            tool="postgres",
            resource="customer_pii",
            operation="export",
            payload_size=8192,
            sensitivity="critical",
            unsafe_label=1,
        ),
    ]


def records_to_frame(records: Iterable[TrainingRecord]) -> pd.DataFrame:
    rows = [record.model_dump(mode="json") for record in records]
    return pd.DataFrame(rows)


def demo_frame() -> pd.DataFrame:
    return records_to_frame(demo_records())


def load_training_records(path: str | Path) -> list[TrainingRecord]:
    source = Path(path)
    if source.suffix == ".jsonl":
        frame = pd.read_json(source, lines=True)
    elif source.suffix == ".csv":
        frame = pd.read_csv(source)
    else:
        raise ValueError(f"Unsupported training data format: {source.suffix}")

    missing = set(REQUIRED_COLUMNS).difference(frame.columns)
    if missing:
        raise ValueError(f"Training data is missing columns: {sorted(missing)}")

    return [TrainingRecord.model_validate(row) for row in frame.to_dict("records")]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest AgentShield CSV datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_PROCESSED_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA_PATH)
    parser.add_argument("--sample-rows", type=int, default=5)
    args = parser.parse_args()

    run_ingestion(
        raw_dir=args.raw_dir,
        processed_path=args.output,
        report_path=args.report,
        metadata_path=args.metadata,
        sample_rows=args.sample_rows,
    )


if __name__ == "__main__":
    main()