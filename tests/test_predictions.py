import json
from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from mlops_project import export_predictions as export_module
from mlops_project.data import FEATURES, prepare_dataset, split_dataset
from mlops_project.predictions import prediction_summary, read_predictions


def test_prediction_csv_preserves_values_and_statistics():
    values = read_predictions(BytesIO(b"listing_id,price_gbp\n1,-10\n2,0\n3,10\n4,100\n"))
    assert values.tolist() == [-10.0, 0.0, 10.0, 100.0]
    assert prediction_summary(values) == pytest.approx({
        "count": 4, "mean": 25, "median": 5, "p05": -8.5,
        "p95": 86.5, "min": -10, "max": 100, "negative_count": 1,
    })


@pytest.mark.parametrize("content", [
    b"", b"price_gbp\n", b"price\n10\n", b"price_gbp\nno-price\n",
    b"price_gbp\nNaN\n", b"price_gbp\ninf\n", b"price_gbp\nTrue\n",
    b"price_gbp\n10\n\n20\n", b"price_gbp\n1,2\n", b'price_gbp\n"unfinished',
    b"price_gbp\n\xff\n",
])
def test_invalid_prediction_csv_is_rejected(content):
    with pytest.raises(ValueError):
        read_predictions(BytesIO(content))


def test_export_uses_saved_model_for_both_snapshots(
    tmp_path, monkeypatch, listing_data, model_path, fitted_model,
):
    monkeypatch.setattr(
        export_module, "load_dataset",
        lambda: (listing_data.copy(), {"etag": "test-etag"}),
    )
    output_dir = tmp_path / "predictions"
    report = export_module.export_predictions(model_path, output_dir)
    clean, _ = prepare_dataset(listing_data)
    splits = split_dataset(clean)
    for name in ("validation", "test"):
        path = output_dir / f"{name}_predictions.csv"
        exported = pd.read_csv(path)
        expected_frame = splits[name]
        assert exported.columns.tolist() == ["listing_id", "snapshot_date", "price_gbp"]
        pd.testing.assert_frame_equal(exported.iloc[:, :2], expected_frame.iloc[:, :2])
        np.testing.assert_allclose(
            read_predictions(path), fitted_model.predict(expected_frame[FEATURES]),
        )
        assert report["files"][name]["rows"] == len(expected_frame)
    assert json.loads((output_dir / "metadata.json").read_text()) == report
