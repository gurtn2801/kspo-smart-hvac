"""다음 시간 시작 시각을 기준으로 달력 및 과거 관측 피처를 구성한다."""

import pandas as pd

from .config import YEAR

TARGET = "actual_occupancy"
LAGS = (1, 2, 3, 24, 168)
BASE_FEATURES = ("hour", "weekday_number", "month", "is_weekend", "is_holiday", *(f"occupancy_lag_{n}h" for n in LAGS))
WEATHER_INPUTS = {"temperature": "temperature_lag_1h", "humidity": "humidity_lag_1h", "wind_speed": "wind_speed_lag_1h",
                  "precipitation_raw": "precipitation_lag_1h", "solar_radiation_raw": "solar_radiation_lag_1h"}
RAIN_CATEGORIES = ("unrecorded", "zero_recorded", "positive", "no_asos_record")
WEATHER_FEATURES = (*WEATHER_INPUTS.values(), *(f"rain_{key}_lag_1h" for key in RAIN_CATEGORIES))
PERFORMANCE_FEATURE = "performance_lag_1h"
FEATURE_SETS = {
    "base": BASE_FEATURES,
    "weather": (*BASE_FEATURES, *WEATHER_FEATURES),
    "weather_performance": (*BASE_FEATURES, *WEATHER_FEATURES, PERFORMANCE_FEATURE),
}
PERIODS = {
    "train": (f"{YEAR}-01-01", f"{YEAR}-06-01"),
    "validation": (f"{YEAR}-06-01", f"{YEAR}-08-01"),
    "test": (f"{YEAR}-10-01", f"{YEAR}-12-07"),
}


def build_features(hourly: pd.DataFrame) -> pd.DataFrame:
    source = hourly.set_index("datetime")
    if not source.index.is_unique:
        raise ValueError("예측 입력에 중복 시간 키가 있습니다.")
    target_hours = source.index.rename("target_hour")
    valid_day = source["day_validity"].eq("valid")
    safe_occupancy = source["parking_occupancy"].where(valid_day)
    calendar_holiday = source["holiday_name_raw"].notna().astype(float).where(source["in_dataset_A"].eq(1))
    calendar_holiday = calendar_holiday.groupby(source.index.normalize()).transform("max")

    features = pd.DataFrame(index=target_hours)
    features["hour"] = target_hours.hour
    features["weekday_number"] = target_hours.day_of_week
    features["month"] = target_hours.month
    features["is_weekend"] = (target_hours.day_of_week >= 5).astype(int)
    features["is_holiday"] = calendar_holiday
    for lag in LAGS:
        features[f"occupancy_lag_{lag}h"] = safe_occupancy.shift(freq=pd.Timedelta(hours=lag))
    for original, name in WEATHER_INPUTS.items():
        weather = source[original].where(valid_day & source["in_dataset_D"].eq(1))
        features[name] = weather.shift(freq="h")
    rain = source["precipitation_category"].where(valid_day)
    for key in RAIN_CATEGORIES:
        features[f"rain_{key}_lag_1h"] = rain.eq(key).astype(float).where(rain.notna()).shift(freq="h")

    performance = source["performance_record"].where(valid_day & source["in_dataset_A"].eq(1))
    features[PERFORMANCE_FEATURE] = performance.shift(freq="h")
    features["observed_performance_at_target"] = performance
    features[TARGET] = safe_occupancy
    # 보조 지표는 별도로 평가하고 점유 예측의 피처 목록에는 포함하지 않는다.
    entries = source["entries"].where(valid_day)
    features["actual_entries"] = entries
    for lag in (1, 24):
        features[f"entries_lag_{lag}h"] = entries.shift(freq=pd.Timedelta(hours=lag))
    return features


def split_hours(features: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    groups, candidate_counts = {}, {}
    for name, (start, end) in PERIODS.items():
        period = features.loc[(features.index >= pd.Timestamp(start)) & (features.index < pd.Timestamp(end))]
        valid_target = period.loc[period[TARGET].notna()]
        candidate_counts[name] = len(valid_target)
        # 두 시차 기준 모델이 모두 예측 가능한 시간에서 모든 모델을 비교한다.
        groups[name] = valid_target.dropna(subset=["occupancy_lag_1h", "occupancy_lag_24h"])
        if groups[name].empty:
            raise ValueError(f"{name} 구간에서 모든 기준 모델을 비교할 수 있는 유효시간이 없습니다.")
    return groups, candidate_counts
