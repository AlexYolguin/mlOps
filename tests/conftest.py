import pickle

import numpy as np
import pandas as pd
import pytest

from mlops_project.data import DATE, FEATURES, SPLIT_DATES, TARGET
from mlops_project.training import create_regressor


@pytest.fixture
def listing_data():
    return pd.DataFrame(
        {
            "listing_id": [101, 102, 103, 104, 101, 105, 101, 106],
            "snapshot_date": ["2026-03-21"] * 4
            + ["2026-06-19"] * 2
            + ["2026-09-17"] * 2,
            "latitude": [51.50, 51.51, 51.52, 51.53, 51.50, 51.54, 51.50, 51.55],
            "longitude": [-0.10, -0.11, -0.12, -0.13, -0.10, -0.14, -0.10, -0.15],
            "accommodates": [2, 3, 6, 4, 2, 4, 2, 5],
            "bathrooms": [1, 2, 9, np.nan, 1, 2, 1.5, 3],
            "bedrooms": [1, 2, 3, 2, 1, 2, 1, 3],
            "beds": [1, 2, 4, 2, 1, 2, 1, 3],
            "minimum_nights": [1, 2, 3, 2, 1, 2, 1, 3],
            "neighbourhood_cleansed": ["Westminster", "Camden"] * 4,
            "property_type": ["Apartment", "House"] * 4,
            "room_type": ["Entire home/apt", "Private room"] * 4,
            "price": [90, 120, 240, 160, 125, 180, 140, 210],
        }
    )


@pytest.fixture
def fitted_model(listing_data):
    train = listing_data.loc[listing_data[DATE] == SPLIT_DATES["train"]]
    return create_regressor().fit(train[FEATURES], train[TARGET])


@pytest.fixture
def model_path(tmp_path, fitted_model):
    path = tmp_path / "model.pkl"
    with path.open("wb") as stream:
        pickle.dump(fitted_model, stream)
    return path
