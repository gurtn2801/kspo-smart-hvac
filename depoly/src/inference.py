"""저장된 주차 점유 모델을 과거의 유효한 목표 시각에 실제로 실행한다."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from .config import MERGED_CSV, PROJECT_ROOT
from .data_loader import load_hourly
from .features import BASE_FEATURES, TARGET, build_features

MODEL_METADATA = Path("models/prediction_metadata.json")
MODEL_FILES = {
    "random_forest": Path("models/random_forest.joblib"),
    "xgboost": Path("models/xgboost.joblib"),
}


@dataclass(frozen=True)
class InferenceResult:
    target_hour: pd.Timestamp
    origin_hour: pd.Timestamp
    actual_occupancy: float
    random_forest: float
    xgboost: float
    persistence: float
    inputs: pd.Series


@lru_cache(maxsize=4)
def _load_models(root_text: str) -> tuple[object, object, tuple[str, ...]]:
    root = Path(root_text)
    metadata = json.loads((root / MODEL_METADATA).read_text(encoding="utf-8"))
    columns = tuple(metadata["model_features_ordered"])
    if columns != tuple(BASE_FEATURES):
        raise ValueError("저장 모델의 입력 열 순서가 현재 코드와 다릅니다.")
    random_forest = joblib.load(root / MODEL_FILES["random_forest"])
    xgboost = joblib.load(root / MODEL_FILES["xgboost"])
    return random_forest, xgboost, columns


def inference_features(root: Path = PROJECT_ROOT) -> pd.DataFrame:
    return build_features(load_hourly(root / MERGED_CSV))


def available_target_hours(root: Path = PROJECT_ROOT) -> pd.DatetimeIndex:
    """실제 모델 평가에 사용한 독립 테스트 시각만 반환한다."""
    predictions = pd.read_csv(
        root / "data/processed/parking_predictions_2025.csv",
        encoding="utf-8-sig",
        usecols=["target_hour"],
        parse_dates=["target_hour"],
    )
    return pd.DatetimeIndex(predictions["target_hour"])


def predict_target(target_hour: pd.Timestamp | str, root: Path = PROJECT_ROOT) -> InferenceResult:
    """목표 시각 이후의 실제값을 입력하지 않고 저장 모델로 한 시간 뒤 점유를 계산한다."""
    stamp = pd.Timestamp(target_hour)
    features = inference_features(root)
    if stamp not in features.index:
        raise ValueError(f"통합 데이터에 없는 목표 시각입니다: {stamp}")
    if stamp not in available_target_hours(root):
        raise ValueError("독립 테스트 구간의 공통 평가 시각만 즉석 예측할 수 있습니다.")

    row = features.loc[stamp]
    if pd.isna(row["occupancy_lag_1h"]) or pd.isna(row["occupancy_lag_24h"]):
        raise ValueError("예측에 필요한 직전 시간 또는 전날 같은 시간의 유효 관측값이 없습니다.")
    random_forest, xgboost, columns = _load_models(str(root.resolve()))
    model_input = row.loc[list(columns)].to_frame().T
    return InferenceResult(
        target_hour=stamp,
        origin_hour=stamp - pd.Timedelta(hours=1),
        actual_occupancy=float(row[TARGET]),
        random_forest=float(random_forest.predict(model_input)[0]),
        xgboost=float(xgboost.predict(model_input)[0]),
        persistence=float(row["occupancy_lag_1h"]),
        inputs=row.loc[list(columns)].copy(),
    )
