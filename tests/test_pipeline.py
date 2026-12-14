import pickle

import numpy as np
import pandas as pd

from mlops_project.data import FEATURES, NUMERIC_FEATURES


def test_pipeline_predictions(listing_data, fitted_model):
    probe = listing_data.loc[4:5, FEATURES].copy()
    probe.loc[4, "bathrooms"] = np.nan
    probe.loc[4, "property_type"] = "Unseen property"
    probe.loc[5, "neighbourhood_cleansed"] = pd.NA

    preprocessor = fitted_model.named_steps["preprocessor"]
    imputer = preprocessor.named_transformers_["numeric"].named_steps["imputer"]
    bathroom_index = NUMERIC_FEATURES.index("bathrooms")
    assert imputer.statistics_[bathroom_index] == 2

    transformed = preprocessor.transform(probe)
    predictions = fitted_model.predict(probe)

    assert transformed.shape[0] == len(probe)
    assert np.isfinite(transformed).all()
    assert predictions.shape == (len(probe),)
    assert np.isfinite(predictions).all()
    assert imputer.statistics_[bathroom_index] == 2


def test_pipeline_pickle(listing_data, fitted_model, model_path):
    probe = listing_data.loc[4:5, FEATURES]
    expected = fitted_model.predict(probe)

    with model_path.open("rb") as stream:
        restored = pickle.load(stream)

    np.testing.assert_allclose(restored.predict(probe), expected, rtol=0, atol=1e-12)
