from fastapi import FastAPI, HTTPException

from feature_selection_service.core.config import get_settings
from feature_selection_service.schemas.requests import FitRequest, FitResponse
from feature_selection_service.services.selection import select_features
from feature_selection_service.utils.dataframe import to_frame


settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Industrial feature selection service for batch and realtime scoring workflows.",
)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "service": settings.app_name, "version": settings.app_version}


@app.get("/readyz")
def readyz() -> dict:
    return {"status": "ready"}


@app.post("/v1/feature-selection", response_model=FitResponse)
def feature_selection(request: FitRequest) -> FitResponse:
    try:
        frame = to_frame(request.data)
        result = select_features(frame, request.target, request.strategy, request.top_k)
        return FitResponse(
            selected_features=result.selected_features,
            ranked_features=result.ranked_features,
            strategy=request.strategy,
            target=request.target,
            diagnostics=result.diagnostics,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

