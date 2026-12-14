import pickle

import numpy as np
import pytest

from mlops_project import train as train_module
from mlops_project.data import DATE, FEATURES, SPLIT_DATES, TARGET


def test_train(listing_data, tmp_path, monkeypatch):
    monkeypatch.setattr(train_module, "load_dataset", lambda: (listing_data, {}))
    model_path = tmp_path / "model.pkl"

    report = train_module.train(model_path)

    assert report["training_rows"] == 4
    assert {name: metrics["rows"] for name, metrics in report["metrics"].items()} == {
        "validation": 2,
        "test": 2,
    }
    with model_path.open("rb") as stream:
        model = pickle.load(stream)

    validation = listing_data.loc[listing_data[DATE] == SPLIT_DATES["validation"]]
    predictions = model.predict(validation[FEATURES])
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
    expected_mae = np.mean(np.abs(validation[TARGET].to_numpy() - predictions))
    assert report["metrics"]["validation"]["MAE_GBP"] == pytest.approx(expected_mae)
