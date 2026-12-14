"""Exercise the real API with a temporary, tiny fitted Pipeline."""

import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops_project.api import app
from mlops_project.data import FEATURES, NUMERIC_FEATURES


@pytest.fixture
def client(monkeypatch, model_path):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    with TestClient(app) as test_client:
        yield test_client


@pytest.mark.parametrize(
    "missing_and_unknown", [False, True], ids=["ordinary", "null-and-unknown"]
)
def test_predict(client, listing_data, fitted_model, missing_and_unknown):
    payload = listing_data.loc[0, FEATURES].to_dict()
    if missing_and_unknown:
        payload["bathrooms"] = None
        payload["property_type"] = "Unseen property"

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"price_gbp"}
    price = body["price_gbp"]
    assert type(price) in (int, float)
    assert math.isfinite(price)

    frame = pd.DataFrame([payload], columns=FEATURES)
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
    expected = float(fitted_model.predict(frame)[0])
    assert price == pytest.approx(expected)


@pytest.mark.parametrize(
    "changes",
    [None, {"latitude": 90.01}, {"accommodates": "2"}, {"price": 100}],
    ids=["missing-fields", "out-of-range", "strict-number", "extra-target"],
)
def test_predict_invalid_input(client, listing_data, changes):
    payload = {} if changes is None else listing_data.loc[0, FEATURES].to_dict()
    if changes is not None:
        payload.update(changes)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]
