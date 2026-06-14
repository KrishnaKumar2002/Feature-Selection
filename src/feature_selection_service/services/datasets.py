from __future__ import annotations

from pathlib import Path


KAGGLE_APS_DATASET = "uciml/aps-failure-at-scania-trucks-data-set"
KAGGLE_SECOM_DATASET = "paresh2047/uci-semcom"
KAGGLE_CMAPSS_DATASET = "behrad3d/nasa-cmaps"


def kaggle_dataset_hint(dataset_slug: str) -> str:
    return (
        "Use kagglehub or the Kaggle API to download this dataset: "
        f"`{dataset_slug}`. The files are stored in a Kaggle-managed cache or a local target directory."
    )


def default_data_dir() -> Path:
    return Path("data")

