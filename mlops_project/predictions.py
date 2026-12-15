"""Read prediction CSV files and describe prices in GBP."""

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype

PREDICTION_COLUMN = "price_gbp"


def read_predictions(source) -> pd.Series:
    """Read a path or file-like CSV; preserve every prediction and its order."""
    try:
        frame = pd.read_csv(source, skip_blank_lines=False)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError):
        raise ValueError("Не удалось прочитать CSV. Нужен CSV в кодировке UTF-8.") from None

    if PREDICTION_COLUMN not in frame:
        raise ValueError(f"В CSV нужен столбец {PREDICTION_COLUMN} с прогнозами в GBP.")
    if frame.empty:
        raise ValueError("CSV не содержит предсказаний.")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Число полей в строках CSV не совпадает с заголовком.")

    values = pd.to_numeric(frame[PREDICTION_COLUMN], errors="coerce")
    if is_bool_dtype(values) or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("price_gbp должен содержать только числа без пропусков и бесконечностей.")
    return values.astype(float)


def prediction_summary(values: pd.Series) -> dict:
    """Summarise validated predictions, including negative values and tails."""
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "p05": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)),
        "min": float(values.min()),
        "max": float(values.max()),
        "negative_count": int((values < 0).sum()),
    }
