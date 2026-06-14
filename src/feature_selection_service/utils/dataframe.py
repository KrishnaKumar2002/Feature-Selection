from __future__ import annotations

import pandas as pd


def to_frame(records: list[dict]) -> pd.DataFrame:
    if not records:
        raise ValueError("data must not be empty")
    return pd.DataFrame.from_records(records)


def coerce_numeric(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for col in columns:
        result[col] = pd.to_numeric(result[col], errors="coerce")
    return result

