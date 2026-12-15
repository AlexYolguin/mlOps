"""Export June and September predictions from a saved Pipeline."""

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from .data import DATE, FEATURES, ID, load_dataset, prepare_dataset, split_dataset
from .predictions import PREDICTION_COLUMN


def export_predictions(model_path: Path, output_dir: Path) -> dict:
    """Apply one saved model to both snapshots and write CSV plus source metadata."""
    model_bytes = model_path.read_bytes()
    model = pickle.loads(model_bytes)
    raw, source = load_dataset()
    clean, _ = prepare_dataset(raw)
    splits = split_dataset(clean)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "model_path": str(model_path),
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "source": source,
        "files": {},
    }
    for name in ("validation", "test"):
        frame = splits[name]
        result = frame[[ID, DATE]].copy()
        predictions = np.asarray(model.predict(frame[FEATURES]), dtype=float)
        if predictions.shape != (len(frame),) or not np.isfinite(predictions).all():
            raise ValueError("Model must return one finite prediction per row")
        result[PREDICTION_COLUMN] = predictions
        path = output_dir / f"{name}_predictions.csv"
        result.to_csv(path, index=False)
        report["files"][name] = {
            "path": str(path),
            "rows": len(result),
            "snapshot_date": str(frame[DATE].iloc[0]),
        }
    (output_dir / "metadata.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path("models/model.pkl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions"))
    args = parser.parse_args()
    try:
        report = export_predictions(args.model_path, args.output_dir)
    except (OSError, ValueError, RuntimeError, pickle.UnpicklingError) as error:
        print(f"Prediction export failed: {type(error).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
