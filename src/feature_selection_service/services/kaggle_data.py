from __future__ import annotations

from pathlib import Path

import pandas as pd

from feature_selection_service.services.datasets import KAGGLE_APS_DATASET


def download_dataset(dataset_slug: str = KAGGLE_APS_DATASET, output_dir: str | Path = "data") -> Path:
    try:
        import kagglehub
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError("kagglehub is required to download Kaggle datasets") from exc

    cache_path = kagglehub.dataset_download(dataset_slug)
    source = Path(cache_path)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    if source.is_file():
        target = destination / source.name
        target.write_bytes(source.read_bytes())
        return target

    copied_any = False
    for item in source.rglob("*"):
        if item.is_file():
            relative = item.relative_to(source)
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(item.read_bytes())
            copied_any = True

    if not copied_any:
        raise RuntimeError(f"dataset download returned no files for {dataset_slug}")

    return destination


def load_tabular_file(path: str | Path) -> pd.DataFrame:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"dataset file not found: {file_path}")
    if file_path.suffix.lower() in {".csv", ".txt"}:
        return pd.read_csv(file_path, na_values=["na", "NaN", "nan"])
    if file_path.suffix.lower() in {".parquet"}:
        return pd.read_parquet(file_path)
    raise ValueError(f"unsupported dataset file type: {file_path.suffix}")

