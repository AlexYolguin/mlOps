"""Add word-level features from short property-type labels to the price Pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from .data import FEATURES
from .training import create_regressor


def _fill_text_missing(values: pd.Series) -> pd.Series:
    """Keep missing text as an empty document without modifying the input."""
    return values.fillna("").astype(str)


def create_nlp_regressor() -> Pipeline:
    """Reuse the structured model and add TF-IDF of property_type words/bigrams.

    The same field remains in structured OHE. This adds a representation of
    existing information, not new descriptions. Fit the full Pipeline on train.
    """
    base = create_regressor()
    text = Pipeline([
        ("fill_missing", FunctionTransformer(_fill_text_missing)),
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ])
    preprocessor = ColumnTransformer(
        [
            ("structured", base.named_steps["preprocessor"], FEATURES),
            ("text", text, "property_type"),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", base.named_steps["regressor"]),
    ])
