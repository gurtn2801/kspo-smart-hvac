"""동일 조건에서 기준 운전과 예냉·예열 후보를 비교한다."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .thermal_model import ControlSchedule, SimulationResult, ThermalParameters, simulate


@dataclass(frozen=True)
class CandidateResult:
    start_minutes_before_show: int
    simulation: SimulationResult
    violation_minutes: float
    maximum_violation_c: float
    feasible: bool


@dataclass(frozen=True)
class OptimizationResult:
    candidates: tuple[CandidateResult, ...]
    baseline: CandidateResult
    recommended: CandidateResult | None

    @property
    def comparison(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "start_minutes_before_show": item.start_minutes_before_show,
                "electric_energy_kwh": item.simulation.electric_energy_kwh,
                "thermal_energy_kwh": item.simulation.thermal_energy_kwh,
                "violation_minutes": item.violation_minutes,
                "maximum_violation_c": item.maximum_violation_c,
                "feasible": item.feasible,
            }
            for item in self.candidates
        ])


def comfort_metrics(
    frame: pd.DataFrame,
    show_start_minute: float,
    show_end_minute: float,
    comfort_min_c: float,
    comfort_max_c: float,
    step_minutes: int,
) -> tuple[float, float]:
    event = frame.loc[(frame["minute"] >= show_start_minute) & (frame["minute"] < show_end_minute), "air_temperature_c"]
    lower = np.maximum(comfort_min_c - event.to_numpy(), 0)
    upper = np.maximum(event.to_numpy() - comfort_max_c, 0)
    violation = np.maximum(lower, upper)
    return float(np.count_nonzero(violation > 1e-9) * step_minutes), float(violation.max(initial=0))


def optimize_start_time(
    parameters: ThermalParameters,
    minutes: np.ndarray,
    outdoor_temperature_c: np.ndarray,
    solar_w_per_m2: np.ndarray,
    people: np.ndarray,
    show_start_minute: float,
    show_end_minute: float,
    candidates_before_show: list[int],
    setpoint_c: float,
    comfort_min_c: float,
    comfort_max_c: float,
    mode: str,
    initial_air_temperature_c: float,
    initial_mass_temperature_c: float,
    step_minutes: int,
) -> OptimizationResult:
    candidates = []
    for lead in sorted(set(candidates_before_show)):
        control = ControlSchedule(show_start_minute - lead, show_end_minute, setpoint_c, mode)
        result = simulate(parameters, minutes, outdoor_temperature_c, solar_w_per_m2, people, control,
                          initial_air_temperature_c, initial_mass_temperature_c)
        violation, maximum = comfort_metrics(result.frame, show_start_minute, show_end_minute,
                                             comfort_min_c, comfort_max_c, step_minutes)
        candidates.append(CandidateResult(lead, result, violation, maximum, violation == 0))
    baseline = next((item for item in candidates if item.start_minutes_before_show == 0), None)
    if baseline is None:
        raise ValueError("기준 운전 비교를 위해 후보에 0분을 포함해야 합니다.")
    feasible = [item for item in candidates if item.feasible]
    recommended = min(feasible, key=lambda item: item.simulation.electric_energy_kwh) if feasible else None
    return OptimizationResult(tuple(candidates), baseline, recommended)


def sensitivity_analysis(
    parameters: ThermalParameters,
    resistance_scales: tuple[float, ...],
    capacity_scales: tuple[float, ...],
    **optimization_inputs,
) -> pd.DataFrame:
    """실측하지 못한 R·C를 비율로 바꿔 추천 결과의 민감도를 계산한다."""
    rows = []
    for resistance_scale in resistance_scales:
        for capacity_scale in capacity_scales:
            varied = replace(
                parameters,
                outdoor_air_resistance_k_per_w=parameters.outdoor_air_resistance_k_per_w * resistance_scale,
                mass_air_resistance_k_per_w=parameters.mass_air_resistance_k_per_w * resistance_scale,
                air_capacity_j_per_k=parameters.air_capacity_j_per_k * capacity_scale,
                mass_capacity_j_per_k=parameters.mass_capacity_j_per_k * capacity_scale,
            )
            result = optimize_start_time(parameters=varied, **optimization_inputs)
            recommended = result.recommended
            rows.append({
                "resistance_scale": resistance_scale,
                "capacity_scale": capacity_scale,
                "feasible_candidates": sum(candidate.feasible for candidate in result.candidates),
                "recommended_start_minutes_before_show": (
                    recommended.start_minutes_before_show if recommended else np.nan
                ),
                "recommended_electric_energy_kwh": (
                    recommended.simulation.electric_energy_kwh if recommended else np.nan
                ),
                "minimum_violation_minutes": min(candidate.violation_minutes for candidate in result.candidates),
            })
    return pd.DataFrame(rows)


def write_reference_outputs(root: Path) -> tuple[Path, ...]:
    """설정 파일의 기준 시나리오를 실행해 비교 CSV와 보고서를 작성한다."""
    from .scenarios import audience_profile, historical_weather, load_scenario

    config = load_scenario(root / "config/scenario.yaml")
    reference = config["reference_scenario"]
    step = int(config["simulation"]["step_minutes"])
    warmup = int(config["simulation"]["warmup_hours"] * 60)
    show_start = warmup
    show_end = show_start + int(reference["show_duration_minutes"])
    finish = show_end + int(config["simulation"]["finish_minutes_after_show"])
    minutes = np.arange(0, finish + step, step, dtype=float)
    event_clock = pd.Timestamp(f"{reference['date']} {reference['show_start']}")
    weather = historical_weather(event_clock - pd.Timedelta(minutes=warmup), len(minutes), step, root)
    people = audience_profile(minutes, show_start, show_end, int(config["occupancy"]["people"]),
                              int(config["occupancy"]["entry_start_minutes_before_show"]),
                              int(config["occupancy"]["exit_duration_minutes"]))
    parameters = ThermalParameters.from_config(config)
    comfort = config["comfort"]
    mode = reference["mode"]
    if mode == "cooling":
        setpoint, lower, upper = comfort["cooling_setpoint_c"], comfort["cooling_min_c"], comfort["cooling_max_c"]
    else:
        setpoint, lower, upper = comfort["heating_setpoint_c"], comfort["heating_min_c"], comfort["heating_max_c"]
    result = optimize_start_time(
        parameters, minutes, weather.temperature_c, weather.solar_w_per_m2, people, show_start, show_end,
        list(config["simulation"]["start_candidates_minutes_before_show"]), setpoint, lower, upper, mode,
        float(reference["initial_air_temperature_c"]), float(reference["initial_mass_temperature_c"]), step,
    )
    shared_inputs = {
        "minutes": minutes,
        "outdoor_temperature_c": weather.temperature_c,
        "solar_w_per_m2": weather.solar_w_per_m2,
        "people": people,
        "show_start_minute": show_start,
        "show_end_minute": show_end,
        "candidates_before_show": list(config["simulation"]["start_candidates_minutes_before_show"]),
        "setpoint_c": setpoint,
        "comfort_min_c": lower,
        "comfort_max_c": upper,
        "mode": mode,
        "initial_air_temperature_c": float(reference["initial_air_temperature_c"]),
        "initial_mass_temperature_c": float(reference["initial_mass_temperature_c"]),
        "step_minutes": step,
    }
    sensitivity = sensitivity_analysis(parameters, (0.7, 1.0, 1.3), (0.7, 1.0, 1.3), **shared_inputs)
    csv_path = root / "data/processed/hvac_scenario_comparison.csv"
    sensitivity_path = root / "data/processed/hvac_sensitivity.csv"
    report_path = root / "reports/hvac_optimization.md"
    specification_report_path = root / "reports/optimization.md"
    figure_path = root / "reports/figures/13_hvac_optimization.png"
    result.comparison.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    sensitivity.to_csv(sensitivity_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    recommended = result.recommended
    if recommended:
        recommendation = f"공연 {recommended.start_minutes_before_show}분 전"
        energy = f"{recommended.simulation.electric_energy_kwh:,.1f} kWh"
    else:
        recommendation, energy = "충족 후보 없음", "해당 없음"
    if recommended and result.baseline.feasible and result.baseline.simulation.electric_energy_kwh:
        saving = (result.baseline.simulation.electric_energy_kwh - recommended.simulation.electric_energy_kwh) / result.baseline.simulation.electric_energy_kwh * 100
        saving_line = f"기준 운전 대비 시뮬레이션 기반 절감률은 **{saving:+.1f}%**다."
    else:
        saving_line = "기준 운전이 쾌적조건을 충족하지 않아 절감률은 산정하지 않았다."
    table = result.comparison.copy()
    table["feasible"] = table["feasible"].map({True: "충족", False: "미충족"})
    rows = [
        "# KSPO DOME 공조 시작 시각 비교", "",
        "## 기준 시나리오", "",
        f"- 공연은 {reference['date']} {reference['show_start']}부터 {reference['show_duration_minutes']}분 동안 진행한다고 가정했다.",
        f"- 관객은 {config['occupancy']['people']:,}명이며 서울 ASOS 108의 외기온도와 일사를 사용했다.",
        f"- 초기 실내와 열질량 온도는 각각 {reference['initial_air_temperature_c']:.1f}°C다.",
        f"- ASOS 일사 공란 {weather.assumed_solar_hours}개 시간은 태양고도로 야간을 확인해 0 W/m²로 처리했다.", "",
        "## 비교 결과", "",
        "| 공연 전 시작 분 | 예상 전력량 kWh | 공급 열량 kWh thermal | 이탈 시간 분 | 최대 이탈 °C | 쾌적조건 |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in table.itertuples(index=False):
        rows.append(f"| {row.start_minutes_before_show:.0f} | {row.electric_energy_kwh:,.1f} | {row.thermal_energy_kwh:,.1f} | {row.violation_minutes:.0f} | {row.maximum_violation_c:.2f} | {row.feasible} |")
    rows.extend(["", "![공조 시작 시각별 예상 전력량과 쾌적성](figures/13_hvac_optimization.png)", "",
                 "## 판단", "", f"추천 시작 시점은 **{recommendation}**이며 예상 전력량은 **{energy}**다.",
                 saving_line, "",
                 "## R·C 민감도", "",
                 "실측하지 못한 두 열저항과 두 열용량을 각각 기본값의 70%, 100%, 130%로 함께 조정했다.", "",
                 "| 열저항 배율 | 열용량 배율 | 충족 후보 수 | 추천 시작 분 | 추천 전력량 kWh | 최소 이탈 분 |",
                 "|---:|---:|---:|---:|---:|---:|"])
    for row in sensitivity.itertuples(index=False):
        lead = "없음" if pd.isna(row.recommended_start_minutes_before_show) else f"{row.recommended_start_minutes_before_show:.0f}"
        energy_value = "없음" if pd.isna(row.recommended_electric_energy_kwh) else f"{row.recommended_electric_energy_kwh:,.1f}"
        rows.append(f"| {row.resistance_scale:.1f} | {row.capacity_scale:.1f} | {row.feasible_candidates} | {lead} | {energy_value} | {row.minimum_violation_minutes:.0f} |")
    rows.extend(["", "실제 건물 열저항·열용량·설비효율을 확보하지 못했으므로 결과는 운전 전략 비교용이다. 가정과 적용 범위는 [2R2C 시뮬레이션 가정](assumptions.md)에 기록했다."])
    report = "\n".join(rows) + "\n"
    report_path.write_text(report, encoding="utf-8")
    specification_report_path.write_text(report, encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure, energy_axis = plt.subplots(figsize=(9, 5.2))
    colors = table["feasible"].map({"충족": "#2E8B57", "미충족": "#C65D45"})
    energy_axis.bar(table["start_minutes_before_show"], table["electric_energy_kwh"], width=20,
                    color=colors, alpha=0.86)
    energy_axis.set(xlabel="HVAC start before show (minutes)", ylabel="Electric energy (kWh)")
    energy_axis.invert_xaxis()
    comfort_axis = energy_axis.twinx()
    comfort_axis.plot(table["start_minutes_before_show"], table["violation_minutes"], color="#263B59",
                      marker="o", linewidth=2, label="Comfort violation")
    comfort_axis.set_ylabel("Comfort violation (minutes)")
    energy_axis.grid(axis="y", alpha=0.2)
    figure.suptitle("KSPO DOME HVAC start-time comparison")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return csv_path, sensitivity_path, report_path, specification_report_path, figure_path


def run() -> None:
    from .config import PROJECT_ROOT

    for path in write_reference_outputs(PROJECT_ROOT):
        print(path)


if __name__ == "__main__":
    run()
