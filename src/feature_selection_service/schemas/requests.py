from typing import Literal

from pydantic import BaseModel, Field


SelectionStrategy = Literal["ensemble", "mrmr", "lasso", "tree", "variance", "mutual_info"]


class ColumnSpec(BaseModel):
    name: str
    dtype: Literal["numeric", "categorical", "datetime", "boolean"] = "numeric"


class FitRequest(BaseModel):
    target: str
    strategy: SelectionStrategy = "ensemble"
    top_k: int = Field(default=20, ge=1)
    columns: list[ColumnSpec] | None = None
    data: list[dict]


class FitResponse(BaseModel):
    selected_features: list[str]
    ranked_features: list[dict]
    strategy: str
    target: str
    diagnostics: dict

