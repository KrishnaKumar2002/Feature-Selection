from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression, VarianceThreshold
from sklearn.linear_model import Lasso, LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler


@dataclass
class SelectionResult:
    selected_features: list[str]
    ranked_features: list[dict]
    diagnostics: dict


def _encode_frame(frame: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    X = frame.drop(columns=[target]).copy()
    y = frame[target].copy()
    for col in X.columns:
        if X[col].dtype == "object" or str(X[col].dtype).startswith("category"):
            X[col] = LabelEncoder().fit_transform(X[col].astype(str).fillna("__missing__"))
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")
            X[col] = X[col].fillna(X[col].median())
    return X, y


def _mutual_information_scores(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    if y.dtype.kind in "ifc" and y.nunique() > 20:
        scores = mutual_info_regression(X, y, random_state=42)
    else:
        scores = mutual_info_classif(X, y, random_state=42)
    return dict(zip(X.columns, scores, strict=True))


def _tree_scores(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    if y.dtype.kind in "ifc" and y.nunique() > 20:
        model = ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    else:
        model = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X, y)
    return dict(zip(X.columns, model.feature_importances_, strict=True))


def _lasso_scores(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    scaler = StandardScaler()
    xs = scaler.fit_transform(X)
    if y.dtype.kind in "ifc" and y.nunique() > 20:
        model = Lasso(alpha=0.01, random_state=42, max_iter=10000)
        model.fit(xs, y)
        return dict(zip(X.columns, np.abs(model.coef_), strict=True))
    encoder = LabelEncoder()
    ys = encoder.fit_transform(y.astype(str))
    model = LogisticRegression(max_iter=1000)
    model.fit(xs, ys)
    coef = np.abs(model.coef_).mean(axis=0)
    return dict(zip(X.columns, coef, strict=True))


def _variance_scores(X: pd.DataFrame) -> dict[str, float]:
    vt = VarianceThreshold()
    vt.fit(X)
    variances = X.var(axis=0, numeric_only=True).fillna(0.0)
    return variances.to_dict()


def _mrmr_scores(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    mi = _mutual_information_scores(X, y)
    corr = X.corr(numeric_only=True).abs().fillna(0.0)
    scores: dict[str, float] = {}
    for col in X.columns:
        redundancy = float(corr[col].drop(labels=[col], errors="ignore").mean() or 0.0)
        scores[col] = max(mi[col] - redundancy, 0.0)
    return scores


def _normalize(scores: dict[str, float]) -> dict[str, float]:
    values = np.array(list(scores.values()), dtype=float)
    if values.size == 0 or np.isclose(values.max(), values.min()):
        return {k: 0.0 for k in scores}
    mn, mx = values.min(), values.max()
    return {k: float((v - mn) / (mx - mn)) for k, v in scores.items()}


def select_features(frame: pd.DataFrame, target: str, strategy: str, top_k: int) -> SelectionResult:
    if target not in frame.columns:
        raise ValueError(f"target column '{target}' not found")
    X, y = _encode_frame(frame, target)
    strategies = {
        "mutual_info": _mutual_information_scores(X, y),
        "tree": _tree_scores(X, y),
        "lasso": _lasso_scores(X, y),
        "variance": _variance_scores(X),
        "mrmr": _mrmr_scores(X, y),
    }
    if strategy == "ensemble":
        combined: dict[str, float] = {col: 0.0 for col in X.columns}
        for name, score_map in strategies.items():
            norm = _normalize(score_map)
            weight = 1.0 if name in {"tree", "mrmr"} else 0.8
            for col, score in norm.items():
                combined[col] += weight * score
        ranked = sorted(combined.items(), key=lambda item: item[1], reverse=True)
        diagnostics = {"strategy_breakdown": {k: _normalize(v) for k, v in strategies.items()}}
    else:
        score_map = strategies.get(strategy)
        if score_map is None:
            raise ValueError(f"unsupported strategy '{strategy}'")
        ranked = sorted(score_map.items(), key=lambda item: item[1], reverse=True)
        diagnostics = {"strategy_breakdown": {strategy: _normalize(score_map)}}
    selected = [name for name, _ in ranked[:top_k]]
    ranked_features = [{"feature": name, "score": float(score)} for name, score in ranked]
    diagnostics["feature_count"] = len(X.columns)
    diagnostics["selected_count"] = len(selected)
    return SelectionResult(selected, ranked_features, diagnostics)
