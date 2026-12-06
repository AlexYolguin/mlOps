"""Read S3, train the price Pipeline, evaluate it and save model.pkl."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

from .data import FEATURES, TARGET, load_dataset, prepare_dataset, split_dataset
from .training import create_regressor, evaluate_regression


def train(model_path: Path) -> dict:
    """Train on March and evaluate the fixed procedure on later snapshots."""
    raw, source_metadata = load_dataset()
    clean, audit = prepare_dataset(raw)
    parts = split_dataset(clean)
    training = parts["train"]

    pipeline = create_regressor()
    pipeline.fit(training[FEATURES], training[TARGET])

    metrics = {}
    for split in ("validation", "test"):
        part = parts[split]
        predictions = pipeline.predict(part[FEATURES])
        metrics[split] = {
            "rows": len(part),
            **evaluate_regression(part[TARGET], predictions),
        }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, suffix=".tmp", delete=False) as stream:
        temporary_path = Path(stream.name)
    try:
        with temporary_path.open("wb") as stream:
            pickle.dump(pipeline, stream, protocol=pickle.HIGHEST_PROTOCOL)
        temporary_path.replace(model_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    return {
        "source": source_metadata,
        "audit": audit.to_dict(orient="records"),
        "fitted_split": "train",
        "training_rows": len(training),
        "input_features": len(FEATURES),
        "metrics": metrics,
        "model": {
            "path": str(model_path),
            "bytes": model_path.stat().st_size,
            "estimator": type(pipeline.named_steps["regressor"]).__name__,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/model.pkl"),
        help="Output path for the full trained Pipeline (default: models/model.pkl)",
    )
    args = parser.parse_args()
    try:
        report = train(args.model_path)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    except Exception as error:
        print(f"Training failed: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
