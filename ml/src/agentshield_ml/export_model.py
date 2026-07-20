from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib

from agentshield_ml.train import train_model


def export_model(output_path: str | Path, metadata_path: str | Path | None = None) -> None:
    output = Path(output_path)
    metadata = Path(metadata_path) if metadata_path else output.with_suffix(".metadata.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    model = train_model()
    joblib.dump(model, output)
    metadata.write_text(
        json.dumps(
            {
                "model_name": "agentshield-starter-risk-model",
                "created_at": datetime.now(timezone.utc).isoformat(),
                "format": "joblib",
                "artifact": str(output),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the AgentShield starter model and metadata.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/model.joblib"))
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    export_model(args.output, args.metadata)


if __name__ == "__main__":
    main()
