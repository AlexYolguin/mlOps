"""Read-only S3 preflight: report metadata and sample schema, never data rows."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import closing
from pathlib import Path

import boto3
import pandas as pd
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return result


def inspect_s3(rows: int) -> dict:
    """Inspect the first rows, without treating them as a representative sample."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)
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
    with closing(boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ.get("AWS_DEFAULT_REGION", "ru-central1"),
        config=Config(
            signature_version="s3v4",
            connect_timeout=5,
            read_timeout=20,
            retries={"mode": "standard", "total_max_attempts": 2},
        ),
    )) as client:
        metadata = client.head_object(Bucket=bucket, Key=key)
        options = {"Bucket": bucket, "Key": key}
        if metadata.get("VersionId"):
            options["VersionId"] = metadata["VersionId"]
        elif metadata.get("ETag"):
            options["IfMatch"] = metadata["ETag"]
        response = client.get_object(**options)
        with closing(response["Body"]) as body:
            frame = pd.read_csv(body, nrows=rows)

    return {
        "source": {"bucket": bucket, "key": key},
        "object_bytes": int(metadata["ContentLength"]),
        "last_modified": metadata["LastModified"].isoformat(),
        "etag": metadata.get("ETag"),
        "version_id": metadata.get("VersionId"),
        "read_scope": "first_rows",
        "requested_rows": rows,
        "rows_sampled": len(frame),
        "columns_count": len(frame.columns),
        "duplicate_rows_in_sample": int(frame.duplicated().sum()),
        "columns": [
            {
                "name": name,
                "inferred_sample_dtype": str(frame[name].dtype),
                "missing_in_sample": int(frame[name].isna().sum()),
                "distinct_non_null_in_sample": int(frame[name].nunique()),
            }
            for name in frame.columns
        ],
        "limitations": [
            "Only the beginning of CSV is inspected; it may be sorted.",
            "Types and counts describe the sample, not the whole dataset.",
            "CSV row count, temporal split, target and leakage are not validated.",
            "ETag is an object identifier, not necessarily an MD5 checksum.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=positive_int, default=1000)
    args = parser.parse_args()
    try:
        report = inspect_s3(args.rows)
    except ValueError as exc:
        # Only our missing-variable error is safe to show verbatim.
        message = str(exc)
        if message.startswith("Missing environment variables:"):
            print(message, file=sys.stderr)
        else:
            print("CSV inspection failed: ValueError", file=sys.stderr)
        return 1
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "ClientError")
        safe_code = code if str(code).replace("_", "").isalnum() else "ClientError"
        print(f"S3 request failed: {safe_code}", file=sys.stderr)
        return 1
    except (BotoCoreError, pd.errors.ParserError, UnicodeError) as exc:
        print(f"S3/CSV inspection failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
