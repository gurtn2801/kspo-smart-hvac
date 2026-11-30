"""관객과 외기 시나리오를 2R2C 계산 시간축에 맞춘다."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .config import MERGED_CSV, PROJECT_ROOT

SCENARIO_FILE = Path("config/scenario.yaml")


def load_scenario(path: Path | None = None) -> dict:
    selected = path or PROJECT_ROOT / SCENARIO_FILE
    with selected.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def audience_profile(
    minutes: np.ndarray,
    show_start_minute: float,
    show_end_minute: float,
    people: int,
    entry_minutes: int,
    exit_minutes: int,
) -> np.ndarray:
    """선형 입장, 공연 중 재실, 선형 퇴장으로 구성한 인원 프로파일."""
    entry_start = show_start_minute - entry_minutes
    profile = np.zeros_like(minutes, dtype=float)
    entering = (minutes >= entry_start) & (minutes < show_start_minute)
    profile[entering] = people * (minutes[entering] - entry_start) / max(entry_minutes, 1)
    profile[(minutes >= show_start_minute) & (minutes <= show_end_minute)] = people
    leaving = (minutes > show_end_minute) & (minutes < show_end_minute + exit_minutes)
    profile[leaving] = people * (1 - (minutes[leaving] - show_end_minute) / max(exit_minutes, 1))
    return profile


def constant_weather(steps: int, outdoor_temperature_c: float, solar_w_per_m2: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    return np.full(steps, outdoor_temperature_c, dtype=float), np.full(steps, solar_w_per_m2, dtype=float)


@dataclass(frozen=True)
class HistoricalWeather:
    temperature_c: np.ndarray
    solar_w_per_m2: np.ndarray
    assumed_solar_hours: int


def solar_elevation_degrees(stamps: pd.DatetimeIndex) -> np.ndarray:
    """NOAA 근사식으로 서울 ASOS 108 위치의 태양고도를 계산한다."""
    latitude = np.deg2rad(37.5714)
    longitude = 126.9658
    timezone_hours = 9
    day = stamps.day_of_year.to_numpy()
    fractional_hour = stamps.hour.to_numpy() + stamps.minute.to_numpy() / 60
    gamma = 2 * np.pi / 365 * (day - 1 + (fractional_hour - 12) / 24)
    equation_of_time = 229.18 * (
        0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma)
    )
    declination = (
        0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma) + 0.00148 * np.sin(3 * gamma)
    )
    solar_minutes = fractional_hour * 60 + equation_of_time + 4 * longitude - 60 * timezone_hours
    hour_angle = np.deg2rad(solar_minutes / 4 - 180)
    cosine_zenith = (
        np.sin(latitude) * np.sin(declination)
        + np.cos(latitude) * np.cos(declination) * np.cos(hour_angle)
    )
    return 90 - np.rad2deg(np.arccos(np.clip(cosine_zenith, -1, 1)))


def historical_weather(
    start: pd.Timestamp,
    steps: int,
    step_minutes: int,
    root: Path = PROJECT_ROOT,
) -> HistoricalWeather:
    """ASOS 시간자료를 선형 보간한다. 일사 공란은 해당 시간의 0 W/m² 가정으로 표시한다."""
    hourly = pd.read_csv(root / MERGED_CSV, encoding="utf-8-sig", parse_dates=["datetime"])
    source = hourly.set_index("datetime")
    target = pd.date_range(start, periods=steps, freq=f"{step_minutes}min")
    union = source.index.union(target)
    temperature = source["temperature"].reindex(union).interpolate(method="time").reindex(target)
    if temperature.isna().any():
        raise ValueError("선택한 시간 범위의 ASOS 기온을 보간할 수 없습니다.")
    solar_hourly = source["solar_radiation_raw"].copy()
    required_hours = pd.DatetimeIndex(target.floor("h").unique())
    missing_hours = required_hours[solar_hourly.reindex(required_hours).isna()]
    # ASOS 일사는 해당 정시 직전 1시간 누적이므로 직전 구간 중간의 태양고도를 판정한다.
    elevation = solar_elevation_degrees(missing_hours - pd.Timedelta(minutes=30))
    daytime_missing = missing_hours[elevation > 0]
    if len(daytime_missing):
        rendered = ", ".join(stamp.strftime("%Y-%m-%d %H:%M") for stamp in daytime_missing)
        raise ValueError(f"해가 떠 있는 시간의 ASOS 일사가 비어 있어 시뮬레이션할 수 없습니다: {rendered}")
    solar_hourly.loc[missing_hours] = 0.0
    missing = len(missing_hours)
    solar = solar_hourly.reindex(union).interpolate(method="time").reindex(target)
    # 원본 단위 MJ/m²·h를 시간 평균 W/m²로 변환한다.
    return HistoricalWeather(temperature.to_numpy(float), solar.to_numpy(float) * 1_000_000 / 3600, missing)
