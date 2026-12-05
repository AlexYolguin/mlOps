"""Read and validate the course dataset without fitting any transformations."""

from __future__ import annotations

import math
import os
import re
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

TARGET = "price"
ID = "listing_id"
DATE = "snapshot_date"
NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
COLUMNS = [ID, DATE, *FEATURES, TARGET]
SPLIT_DATES = {
    "train": "2026-03-21",
    "validation": "2026-06-19",
    "test": "2026-09-17",
}


def load_dataset(env_file: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    """Read the complete CSV from S3; environment values override a local .env.

    The returned DataFrame is raw: call prepare_dataset before training.
    Metadata identifies this read without containing credentials or data rows.
    No CSV or cache is written to disk.
    """
    env_path = (
        Path(env_file)
        if env_file is not None
        else Path(__file__).resolve().parents[1] / ".env"
    )
    load_dotenv(env_path, override=False)
    required = (
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "S3_ENDPOINT_URL",
        "S3_BUCKET",
        "S3_KEY",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))

    bucket, key = os.environ["S3_BUCKET"], os.environ["S3_KEY"]
    try:
        with closing(
            boto3.client(
                "s3",
                endpoint_url=os.environ["S3_ENDPOINT_URL"],
                region_name=os.environ.get("AWS_DEFAULT_REGION", "ru-central1"),
                config=Config(
                    signature_version="s3v4",
                    connect_timeout=5,
                    read_timeout=20,
                    retries={"mode": "standard", "total_max_attempts": 2},
                ),
            )
        ) as client:
            header = client.head_object(Bucket=bucket, Key=key)
            options = {"Bucket": bucket, "Key": key}
            if header.get("VersionId"):
                options["VersionId"] = header["VersionId"]
            elif header.get("ETag"):
                options["IfMatch"] = header["ETag"]
            response = client.get_object(**options)
            with closing(response["Body"]) as body:
                frame = pd.read_csv(body)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", "ClientError"))
        safe_code = code if re.fullmatch(r"[A-Za-z0-9_]+", code) else "ClientError"
        raise RuntimeError(f"S3 request failed: {safe_code}") from None
    except BotoCoreError as error:
        raise RuntimeError(f"S3 access failed: {type(error).__name__}") from None
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as error:
        raise ValueError(f"CSV parsing failed: {type(error).__name__}") from None

    modified = header.get("LastModified")
    metadata = {
        "source": {"bucket": bucket, "key": key},
        "read_at_utc": datetime.now(timezone.utc).isoformat(),
        "object_bytes": int(header["ContentLength"]),
        "last_modified": modified.isoformat() if modified is not None else None,
        "etag": header.get("ETag"),
        "version_id": header.get("VersionId"),
        "rows_loaded": len(frame),
        "columns_loaded": len(frame.columns),
    }
    return frame, metadata


def _validate_frame(frame: pd.DataFrame) -> None:
    """Validate the schema and fixed semantics; do not infer cleaning thresholds."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Dataset must be a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names")
    missing = [name for name in COLUMNS if name not in frame.columns]
    unexpected = [name for name in frame.columns if name not in COLUMNS]
    if missing or unexpected:
        raise ValueError(
            f"Dataset schema mismatch; missing columns: {missing}; "
            f"unexpected columns: {unexpected}"
        )
    if frame.empty:
        raise ValueError("Dataset must contain at least one row")

    for name in [ID, *NUMERIC_FEATURES, TARGET]:
        column = frame[name]
        if (
            is_bool_dtype(column.dtype)
            or is_complex_dtype(column.dtype)
            or not is_numeric_dtype(column.dtype)
        ):
            raise ValueError(f"Column {name} must have a numeric dtype")
        if not column.dropna().map(math.isfinite).all():
            raise ValueError(f"Column {name} contains non-finite numeric values")

    bounds = {
        "latitude": (-90, 90),
        "longitude": (-180, 180),
        "accommodates": (1, None),
        "bathrooms": (0, None),
        "bedrooms": (0, None),
        "beds": (0, None),
        "minimum_nights": (1, None),
    }
    for name, (lower, upper) in bounds.items():
        values = frame[name].dropna()
        if (values < lower).any() or (
            upper is not None and (values > upper).any()
        ):
            expected = f"[{lower}, {upper}]" if upper is not None else f">= {lower}"
            raise ValueError(f"Column {name} must contain values {expected}")

    if frame[ID].isna().any():
        raise ValueError(f"Column {ID} must not contain missing values")
    if (frame[ID] % 1 != 0).any():
        raise ValueError(f"Column {ID} must contain integer identifiers")
    if frame[TARGET].isna().any():
        raise ValueError(f"Column {TARGET} must not contain missing values")
    if (frame[TARGET] <= 0).any():
        raise ValueError(f"Column {TARGET} must contain positive prices")

    for name in CATEGORICAL_FEATURES:
        if not frame[name].dropna().map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"Column {name} must contain strings or missing values")

    dates = frame[DATE]
    if dates.isna().any():
        raise ValueError(f"Column {DATE} must not contain missing values")
    if not dates.map(lambda value: isinstance(value, str)).all():
        raise ValueError(f"Column {DATE} must contain ISO date strings")
    if not dates.isin(SPLIT_DATES.values()).all():
        raise ValueError(
            f"Column {DATE} must contain only the three documented snapshot dates"
        )


def prepare_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate and remove exact 13-field duplicates, preserving temporal records.

    Conflicting records with the same (listing_id, snapshot_date) fail rather
    than being resolved by row order. No imputation, scaling, clipping or target
    filtering is performed. The source DataFrame is not modified.
    """
    _validate_frame(frame)
    clean = frame.loc[:, COLUMNS].drop_duplicates(subset=COLUMNS).copy()
    if clean.duplicated(subset=[ID, DATE], keep=False).any():
        raise ValueError(
            "Conflicting rows share (listing_id, snapshot_date) after exact deduplication"
        )

    audit = []
    for role, snapshot in SPLIT_DATES.items():
        before = frame.loc[frame[DATE] == snapshot]
        after = clean.loc[clean[DATE] == snapshot]
        audit.append(
            {
                "split": role,
                "snapshot_date": snapshot,
                "rows_before": len(before),
                "duplicates_removed": len(before) - len(after),
                "rows_after": len(after),
                "unique_listing_ids": int(after[ID].nunique()),
            }
        )
    return clean.reset_index(drop=True), pd.DataFrame(audit)


def split_dataset(clean_frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Select the documented temporal parts; all three must be nonempty."""
    _validate_frame(clean_frame)
    if clean_frame.duplicated(subset=[ID, DATE], keep=False).any():
        raise ValueError("Call prepare_dataset before splitting duplicate records")
    parts = {}
    for role, snapshot in SPLIT_DATES.items():
        part = clean_frame.loc[clean_frame[DATE] == snapshot, COLUMNS].copy()
        if part.empty:
            raise ValueError(f"The {role} snapshot has no rows")
        parts[role] = part.reset_index(drop=True)
    return parts
