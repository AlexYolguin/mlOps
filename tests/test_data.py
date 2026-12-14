from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest

from mlops_project import data


def test_load_dataset(listing_data, monkeypatch):
    csv_bytes = listing_data.to_csv(index=False).encode("utf-8")
    client = Mock()
    client.head_object.return_value = {
        "ContentLength": len(csv_bytes),
        "ETag": "test-etag",
    }
    client.get_object.return_value = {"Body": BytesIO(csv_bytes)}

    for name, value in {
        "AWS_ACCESS_KEY_ID": "test-key",
        "AWS_SECRET_ACCESS_KEY": "test-secret",
        "S3_ENDPOINT_URL": "https://s3.example.invalid",
        "S3_BUCKET": "test-bucket",
        "S3_KEY": "listings.csv",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(data, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(data.boto3, "client", Mock(return_value=client))

    loaded, metadata = data.load_dataset()

    pd.testing.assert_frame_equal(loaded, listing_data)
    assert metadata["source"] == {"bucket": "test-bucket", "key": "listings.csv"}
    assert metadata["rows_loaded"] == len(listing_data)
    assert metadata["columns_loaded"] == len(listing_data.columns)
    assert metadata["object_bytes"] == len(csv_bytes)


def test_prepare_and_split(listing_data):
    raw = pd.concat([listing_data, listing_data.iloc[[0]]], ignore_index=True)
    before = raw.copy(deep=True)

    clean, audit = data.prepare_dataset(raw)
    parts = data.split_dataset(clean)

    pd.testing.assert_frame_equal(clean, listing_data.loc[:, data.COLUMNS])
    assert audit.set_index("split")["duplicates_removed"].to_dict() == {
        "train": 1,
        "validation": 0,
        "test": 0,
    }
    assert {name: len(part) for name, part in parts.items()} == {
        "train": 4,
        "validation": 2,
        "test": 2,
    }
    for name, snapshot in data.SPLIT_DATES.items():
        assert parts[name][data.DATE].eq(snapshot).all()
    assert clean.loc[clean[data.ID] == 101, data.DATE].nunique() == 3
    pd.testing.assert_frame_equal(raw, before)


def test_missing_column(listing_data):
    incomplete = listing_data.drop(columns=["bedrooms"])

    with pytest.raises(ValueError, match="bedrooms"):
        data.prepare_dataset(incomplete)


def test_conflicting_records(listing_data):
    conflicting_row = listing_data.iloc[[0]].copy(deep=True)
    conflicting_row[data.TARGET] += 1
    raw = pd.concat([listing_data, conflicting_row], ignore_index=True)

    with pytest.raises(ValueError, match="Conflicting"):
        data.prepare_dataset(raw)


@pytest.mark.parametrize(
    "column, value, message",
    [
        ("price", 0, "positive prices"),
        ("price", float("nan"), "price.*missing"),
        ("latitude", float("inf"), "latitude.*non-finite"),
        ("snapshot_date", "2026-01-01", "snapshot_date"),
    ],
    ids=["non-positive-price", "missing-price", "infinite-feature", "unknown-snapshot"],
)
def test_invalid_data(listing_data, column, value, message):
    invalid = listing_data.copy(deep=True)
    if column == "price":
        invalid[column] = invalid[column].astype(float)
    invalid.loc[0, column] = value

    with pytest.raises(ValueError, match=message):
        data.prepare_dataset(invalid)
