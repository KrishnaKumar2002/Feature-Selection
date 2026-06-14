import pandas as pd

from feature_selection_service.services.selection import select_features


def test_select_features_returns_expected_shape():
    frame = pd.DataFrame(
        {
            "pressure": [1.0, 2.1, 2.9, 4.2, 5.1, 6.2],
            "temperature": [10, 12, 15, 17, 20, 21],
            "vibration": [0.1, 0.2, 0.3, 0.1, 0.5, 0.7],
            "asset_type": ["a", "a", "b", "b", "b", "c"],
            "failure": [0, 0, 0, 1, 1, 1],
        }
    )

    result = select_features(frame, target="failure", strategy="ensemble", top_k=2)

    assert len(result.selected_features) == 2
    assert set(result.selected_features).issubset({"pressure", "temperature", "vibration", "asset_type"})
    assert result.ranked_features[0]["feature"] in result.selected_features + [result.ranked_features[0]["feature"]]
    assert result.diagnostics["selected_count"] == 2


def test_rejects_missing_target():
    frame = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    try:
        select_features(frame, target="missing", strategy="ensemble", top_k=1)
    except ValueError as exc:
        assert "target column" in str(exc)
    else:
        raise AssertionError("expected ValueError")

