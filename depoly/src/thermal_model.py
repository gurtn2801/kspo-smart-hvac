"""KSPO DOME 단일 열구역의 가정 기반 2R2C 열모델."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ThermalParameters:
    outdoor_air_resistance_k_per_w: float
    mass_air_resistance_k_per_w: float
    air_capacity_j_per_k: float
    mass_capacity_j_per_k: float
    solar_effective_area_m2: float
    solar_gain_coefficient: float
    sensible_heat_w_per_person: float
    max_cooling_w: float
    max_heating_w: float
    cooling_cop: float
    heating_cop: float
    proportional_gain_w_per_c: float
    solar_to_mass_fraction: float = 0.0

    def __post_init__(self) -> None:
        positive = (
            self.outdoor_air_resistance_k_per_w,
            self.mass_air_resistance_k_per_w,
            self.air_capacity_j_per_k,
            self.mass_capacity_j_per_k,
            self.max_cooling_w,
            self.max_heating_w,
            self.cooling_cop,
            self.heating_cop,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("열저항·열용량·설비용량·COP는 양수여야 합니다.")
        if not 0 <= self.solar_to_mass_fraction <= 1:
            raise ValueError("열질량에 흡수되는 일사 비율은 0~1이어야 합니다.")

    @classmethod
    def from_config(cls, config: dict) -> "ThermalParameters":
        building, occupancy, hvac = config["building"], config["occupancy"], config["hvac"]
        return cls(
            outdoor_air_resistance_k_per_w=building["outdoor_air_resistance_k_per_w"],
            mass_air_resistance_k_per_w=building["mass_air_resistance_k_per_w"],
            air_capacity_j_per_k=building["air_capacity_j_per_k"],
            mass_capacity_j_per_k=building["mass_capacity_j_per_k"],
            solar_effective_area_m2=building["solar_effective_area_m2"],
            solar_gain_coefficient=building["solar_gain_coefficient"],
            sensible_heat_w_per_person=occupancy["sensible_heat_w_per_person"],
            max_cooling_w=hvac["max_cooling_kw"] * 1000,
            max_heating_w=hvac["max_heating_kw"] * 1000,
            cooling_cop=hvac["cooling_cop"],
            heating_cop=hvac["heating_cop"],
            proportional_gain_w_per_c=hvac["proportional_gain_kw_per_c"] * 1000,
            solar_to_mass_fraction=building.get("solar_to_mass_fraction", 0.0),
        )


@dataclass(frozen=True)
class ControlSchedule:
    start_minute: float
    end_minute: float
    setpoint_c: float
    mode: str

    def __post_init__(self) -> None:
        if self.mode not in {"cooling", "heating"}:
            raise ValueError("mode는 cooling 또는 heating이어야 합니다.")


@dataclass(frozen=True)
class SimulationResult:
    frame: pd.DataFrame
    thermal_energy_kwh: float
    electric_energy_kwh: float
    balance_residual_kwh: float


def hvac_output(temperature_c: float, control: ControlSchedule, minute: float, parameters: ThermalParameters) -> float:
    if not control.start_minute <= minute <= control.end_minute:
        return 0.0
    requested = parameters.proportional_gain_w_per_c * (control.setpoint_c - temperature_c)
    if control.mode == "cooling":
        return float(np.clip(requested, -parameters.max_cooling_w, 0.0))
    return float(np.clip(requested, 0.0, parameters.max_heating_w))


def simulate(
    parameters: ThermalParameters,
    minutes: np.ndarray,
    outdoor_temperature_c: np.ndarray,
    solar_w_per_m2: np.ndarray,
    people: np.ndarray,
    control: ControlSchedule,
    initial_air_temperature_c: float,
    initial_mass_temperature_c: float,
) -> SimulationResult:
    """명시적 오일러 적분. 입력 배열 길이와 시간 간격은 동일해야 한다."""
    count = len(minutes)
    if count < 2 or any(len(values) != count for values in (outdoor_temperature_c, solar_w_per_m2, people)):
        raise ValueError("시간축과 입력 배열의 길이를 확인하세요.")
    time_steps = np.diff(minutes) * 60
    if np.any(time_steps <= 0):
        raise ValueError("시간축은 분 단위로 오름차순이어야 합니다.")

    air = np.empty(count)
    mass = np.empty(count)
    q_hvac = np.zeros(count)
    q_people = people * parameters.sensible_heat_w_per_person
    q_solar = solar_w_per_m2 * parameters.solar_effective_area_m2 * parameters.solar_gain_coefficient
    q_solar_mass = q_solar * parameters.solar_to_mass_fraction
    q_solar_air = q_solar - q_solar_mass
    q_outdoor = np.zeros(count)
    q_mass = np.zeros(count)
    air[0], mass[0] = initial_air_temperature_c, initial_mass_temperature_c

    hvac_joules = 0.0
    electrical_joules = 0.0
    residual_joules = 0.0
    for index, dt_seconds in enumerate(time_steps):
        q_outdoor[index] = (outdoor_temperature_c[index] - air[index]) / parameters.outdoor_air_resistance_k_per_w
        q_mass[index] = (mass[index] - air[index]) / parameters.mass_air_resistance_k_per_w
        q_hvac[index] = hvac_output(air[index], control, minutes[index], parameters)
        net_air = q_outdoor[index] + q_mass[index] + q_people[index] + q_solar_air[index] + q_hvac[index]
        net_mass = -q_mass[index] + q_solar_mass[index]
        air[index + 1] = air[index] + net_air * dt_seconds / parameters.air_capacity_j_per_k
        mass[index + 1] = mass[index] + net_mass * dt_seconds / parameters.mass_capacity_j_per_k
        hvac_joules += abs(q_hvac[index]) * dt_seconds
        cop = parameters.cooling_cop if q_hvac[index] < 0 else parameters.heating_cop
        electrical_joules += abs(q_hvac[index]) / cop * dt_seconds
        stored = parameters.air_capacity_j_per_k * (air[index + 1] - air[index]) + parameters.mass_capacity_j_per_k * (mass[index + 1] - mass[index])
        supplied = (q_outdoor[index] + q_people[index] + q_solar[index] + q_hvac[index]) * dt_seconds
        residual_joules += stored - supplied

    q_outdoor[-1] = (outdoor_temperature_c[-1] - air[-1]) / parameters.outdoor_air_resistance_k_per_w
    q_mass[-1] = (mass[-1] - air[-1]) / parameters.mass_air_resistance_k_per_w
    q_hvac[-1] = hvac_output(air[-1], control, minutes[-1], parameters)
    frame = pd.DataFrame({
        "minute": minutes,
        "outdoor_temperature_c": outdoor_temperature_c,
        "air_temperature_c": air,
        "mass_temperature_c": mass,
        "people": people,
        "people_heat_kw": q_people / 1000,
        "solar_heat_kw": q_solar / 1000,
        "solar_air_heat_kw": q_solar_air / 1000,
        "solar_mass_heat_kw": q_solar_mass / 1000,
        "hvac_thermal_kw": q_hvac / 1000,
        "outdoor_heat_kw": q_outdoor / 1000,
        "mass_heat_kw": q_mass / 1000,
    })
    return SimulationResult(frame, hvac_joules / 3_600_000, electrical_joules / 3_600_000, residual_joules / 3_600_000)
