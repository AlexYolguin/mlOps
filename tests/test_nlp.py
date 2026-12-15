import pickle

import numpy as np
import pandas as pd
from scipy.sparse import isspmatrix_csr

from mlops_project.data import DATE, FEATURES, SPLIT_DATES, TARGET
from mlops_project.nlp import create_nlp_regressor
from mlops_project.training import create_regressor


def test_nlp_predictions_preserve_training_state(listing_data):
    train = listing_data.loc[listing_data[DATE] == SPLIT_DATES["train"]].copy()
    original_train = train.copy(deep=True)
    model = create_nlp_regressor().fit(train[FEATURES], train[TARGET])
    preprocessor = model.named_steps["preprocessor"]
    tfidf = preprocessor.named_transformers_["text"].named_steps["tfidf"]
    vocabulary = tfidf.vocabulary_.copy()
    idf = tfidf.idf_.copy()

    probe = listing_data.loc[4:5, FEATURES].copy()
    probe.loc[4, "property_type"] = pd.NA
    probe.loc[5, "property_type"] = "Apartment penthouse"
    probe.loc[5, "neighbourhood_cleansed"] = "Unseen neighbourhood"
    original_probe = probe.copy(deep=True)
    transformed = preprocessor.transform(probe)
    predictions = model.predict(probe)

    assert isspmatrix_csr(transformed)
    assert transformed.shape[0] == len(probe)
    assert np.isfinite(transformed.data).all()
    assert predictions.shape == (len(probe),)
    assert np.isfinite(predictions).all()
    assert "apartment" in vocabulary and "penthouse" not in tfidf.vocabulary_
    assert tfidf.vocabulary_ == vocabulary
    np.testing.assert_array_equal(tfidf.idf_, idf)
    pd.testing.assert_frame_equal(train, original_train)
    pd.testing.assert_frame_equal(probe, original_probe)
    assert model.named_steps["regressor"].get_params() == (
        create_regressor().named_steps["regressor"].get_params()
    )


def test_nlp_learns_words_and_bigrams(listing_data):
    train = listing_data.loc[listing_data[DATE] == SPLIT_DATES["train"]].copy()
    train["property_type"] = [
        "Entire rental unit",
        "Private room in rental unit",
        "Entire rental unit",
        "Private room in rental unit",
    ]
    model = create_nlp_regressor().fit(train[FEATURES], train[TARGET])
    tfidf = (
        model.named_steps["preprocessor"]
        .named_transformers_["text"]
        .named_steps["tfidf"]
    )

    assert {"rental", "unit", "rental unit"} <= set(tfidf.vocabulary_)


def test_nlp_pickle_roundtrip(listing_data, tmp_path):
    train = listing_data.loc[listing_data[DATE] == SPLIT_DATES["train"]]
    model = create_nlp_regressor().fit(train[FEATURES], train[TARGET])
    probe = listing_data.loc[4:5, FEATURES].copy()
    probe.loc[4, "property_type"] = pd.NA
    probe.loc[5, "property_type"] = "Apartment penthouse"
    expected = model.predict(probe)
    path = tmp_path / "nlp_model.pkl"
    with path.open("wb") as stream:
        pickle.dump(model, stream)
    with path.open("rb") as stream:
        restored = pickle.load(stream)

    np.testing.assert_allclose(restored.predict(probe), expected, rtol=0, atol=1e-12)
