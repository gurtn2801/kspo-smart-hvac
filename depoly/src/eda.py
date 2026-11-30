"""Phase 2. `python -m src.eda`로 분석 보고서와 그래프를 생성한다."""

import csv
import os
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from itertools import accumulate
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .config import MERGED_CSV, PROJECT_ROOT, SOURCE_FILES, YEAR
from .data_loader import find_source, load_hourly

PERFORMANCE_GROUPS = ("공연 기록 있음", "공연 기록 없음")
RAIN_GROUPS = {"unrecorded": "강수량 공란", "zero_recorded": "0.0 기록", "positive": "양수 기록"}
DAY_GROUPS = ("평일", "주말")
STATUS_ORDER = ("valid", "caution", "invalid")
MISSING_COLUMNS = {
    "parking_occupancy_a_raw": "A 주차대수", "performance_record": "A 공연 표시",
    "temperature": "기온", "humidity": "습도", "wind_speed": "풍속",
    "precipitation_raw": "강수량", "solar_radiation_raw": "일사량",
}
WEATHER_COLUMNS = {
    "temperature": ("기온", "°C"), "humidity": ("습도", "%"), "wind_speed": ("풍속", "m/s"),
    "precipitation_raw": ("강수량", "mm"), "solar_radiation_raw": ("일사량", "MJ/m²"),
}
DURATION_EDGES = (0, 15, 30, 45, 60, 90, 120, 180, 240, 360, 480, 720, 1440)


@dataclass
class TrafficStats:
    entry_gates: Counter[str] = field(default_factory=Counter)
    exit_gates: Counter[str] = field(default_factory=Counter)
    dwell_seconds: Counter[int] = field(default_factory=Counter)
    excluded_dwell: Counter[str] = field(default_factory=Counter)

    def duration_bins(self) -> list[int]:
        cumulative = list(accumulate(self.dwell_seconds[s] for s in range(1, 86_401)))
        bounds = [0] + [cumulative[minutes * 60 - 1] for minutes in DURATION_EDGES[1:]]
        return [right - left for left, right in zip(bounds, bounds[1:])]

    def duration_quantiles(self, probabilities: tuple[float, ...]) -> list[float]:
        counts = sorted(self.dwell_seconds.items())
        total = self.dwell_seconds.total()
        steps = iter((seconds, so_far) for (seconds, _), so_far in zip(counts, accumulate(n for _, n in counts)))
        seconds, so_far = next(steps)
        values = []
        for p in probabilities:
            while so_far < ceil(p * total):
                seconds, so_far = next(steps)
            values.append(seconds / 60)
        return values


def mark_performance_days(valid: pd.DataFrame) -> pd.DataFrame:
    # max는 A가 관측된 시간만 검사한다. A가 하루 종일 공란이면 날짜 분류도 공란이다.
    result = valid.copy()
    records = result["performance_record"].where(result["in_dataset_A"].eq(1))
    day_has_record = records.groupby(result["date"]).transform("max")
    result["performance_group"] = day_has_record.map({1: PERFORMANCE_GROUPS[0], 0: PERFORMANCE_GROUPS[1]})
    return result


def matched_performance_gap(performance: pd.DataFrame) -> tuple[int, int, float | None]:
    # 같은 월·요일·시각에서 두 유형이 모두 있는 조합만 비교한다.
    keys = ["month", "weekday_number", "hour", "performance_group"]
    grouped = performance.groupby(keys)["parking_occupancy"].agg(["count", "mean"]).unstack()
    present, absent = PERFORMANCE_GROUPS
    if not set(PERFORMANCE_GROUPS).issubset(grouped["count"].columns):
        return 0, 0, None
    weights = grouped["count"][[present, absent]].min(axis=1, skipna=False).dropna()
    if weights.empty:
        return 0, 0, None
    difference = grouped["mean"][present] - grouped["mean"][absent]
    return len(weights), int(weights.sum()), float((difference.loc[weights.index] * weights).sum() / weights.sum())


def lag_correlations(hourly: pd.DataFrame) -> list[tuple[int, int, float]]:
    valid_values = hourly["parking_occupancy"].where(hourly["day_validity"].eq("valid"))
    rows = []
    for lag in (1, 24, 168):
        previous = valid_values.shift(lag)
        paired = valid_values.notna() & previous.notna()
        rows.append((lag, int(paired.sum()), valid_values[paired].corr(previous[paired])))
    return rows


def vehicle_statistics(path: Path, valid_dates: set[date]) -> TrafficStats:
    stats = TrafficStats()
    # ISO 날짜 접두사로 먼저 거르면 무효일 차량의 시각을 변환할 필요가 없다.
    valid_days = {day.isoformat() for day in valid_dates}
    with path.open(encoding=SOURCE_FILES["B"][1], newline="") as handle:
        reader = csv.reader(handle)
        columns = next(reader)
        in_time, out_time, in_gate, out_gate = (columns.index(k) for k in ("entry_time", "exit_time", "entry_gate", "exit_gate"))
        for row in reader:
            entry, exit = row[in_time], row[out_time]
            if exit[:10] in valid_days:
                stats.exit_gates[row[out_gate] or "공란"] += 1
            if entry[:10] not in valid_days:
                continue
            stats.entry_gates[row[in_gate] or "공란"] += 1
            seconds = int((datetime.fromisoformat(exit) - datetime.fromisoformat(entry)).total_seconds())
            if 0 < seconds <= 86_400:
                stats.dwell_seconds[seconds] += 1
            elif seconds > 86_400:
                stats.excluded_dwell["over_24h"] += 1
            else:
                stats.excluded_dwell["negative" if seconds < 0 else "zero"] += 1
    return stats


def correlation_variables(valid: pd.DataFrame) -> pd.DataFrame:
    labels = {"parking_occupancy": "주차 점유", **{key: value[0] for key, value in WEATHER_COLUMNS.items()}}
    return valid[list(labels)].rename(columns=labels)


def monthly_day_counts(hourly: pd.DataFrame) -> pd.DataFrame:
    days = hourly.drop_duplicates("date")
    return days.groupby("month")["day_validity"].value_counts().unstack(fill_value=0).reindex(columns=STATUS_ORDER, fill_value=0)


def number(value: float, digits: int = 1) -> str:
    return f"{value:+,.{digits}f}" if pd.notna(value) else "산출 불가"


def describe_groups(frame: pd.DataFrame, group: str) -> list[str]:
    lines = ["| 구분 | 관측 시간 | 평균 점유 | 중앙값 | 표준편차 |", "|---|---:|---:|---:|---:|"]
    for key, stats in frame.groupby(group, sort=False)["parking_occupancy"].agg(["count", "mean", "median", "std"]).iterrows():
        deviation = f"{stats['std']:,.0f}" if pd.notna(stats["std"]) else "—"
        lines.append(f"| {key} | {int(stats['count']):,} | {stats['mean']:,.0f}대 | {stats['median']:,.0f}대 | {deviation}대 |")
    return lines


def quality_section(hourly: pd.DataFrame, valid: pd.DataFrame) -> list[str]:
    days = hourly.drop_duplicates("date")
    counts = days["day_validity"].value_counts()
    monthly = monthly_day_counts(hourly)
    missing = valid[list(MISSING_COLUMNS)].isna().sum()
    return [
        "## 1. 데이터 품질", "",
        f"2025년 KST {len(hourly):,}시간 중 주차 분석에 사용한 범위는 유효 {counts.get('valid', 0)}일({len(valid):,}시간)이다. "
        f"주의 {counts.get('caution', 0)}일과 무효 {counts.get('invalid', 0)}일은 주차 수요 통계에서 제외했다.", "",
        "| 월 | 유효일 | 주의일 | 무효일 | 유효일 비율 |", "|---|---:|---:|---:|---:|",
        *(f"| {month}월 | {row['valid']} | {row['caution']} | {row['invalid']} | {row['valid'] / row.sum():.1%} |" for month, row in monthly.iterrows()),
        "",
        "| 변수 | 유효시간 중 공란 | 공란 비율 |", "|---|---:|---:|",
        *(f"| {label} | {missing[key]:,} | {missing[key] / len(valid):.1%} |" for key, label in MISSING_COLUMNS.items()),
        "",
        f"유효시간 중 연계데이터 A가 없는 시각은 {valid['in_dataset_A'].eq(0).sum():,}시간, ASOS D가 없는 시각은 "
        f"{valid['in_dataset_D'].eq(0).sum():,}시간이다. 강수·일사는 값 공란을 보존했다. 월별 입차 누락과 절단 근거는 [Phase 1 품질검토](data_quality.md)에 있다.",
        "",
        "![월별 유효일 비율과 변수별 공란](figures/01_data_quality.png)", "",
        "![날짜별·시간대별 자료 확보와 품질 상태](figures/02_hourly_coverage.png)",
    ]


def parking_section(hourly: pd.DataFrame, valid: pd.DataFrame) -> list[str]:
    occupancy = valid["parking_occupancy"]
    hours = valid.groupby("hour")["parking_occupancy"].agg(["mean", "median"])
    all_hours = hourly.groupby("hour")["parking_occupancy"].mean()
    max_row = valid.loc[occupancy.idxmax()]
    return [
        "## 2. 시간대·요일별 주차 점유", "",
        f"유효시간의 점유는 평균 **{occupancy.mean():,.0f}대**, 중앙값 **{occupancy.median():,.0f}대**, "
        f"표준편차 **{occupancy.std():,.0f}대**다. 평균이 가장 높은 시간은 **{hours['mean'].idxmax():02d}시({hours['mean'].max():,.0f}대)**, "
        f"중앙값이 가장 높은 시간은 {hours['median'].idxmax():02d}시({hours['median'].max():,.0f}대)다. "
        f"단일 최대는 {max_row['datetime']:%m월 %d일 %H:%M}의 {max_row['parking_occupancy']:,}대였다.", "",
        *describe_groups(valid, "day_group"), "",
        f"품질 구분 없이 연간 전체를 집계하면 평균 피크는 {all_hours.idxmax():02d}시({all_hours.max():,.0f}대)로 달라진다. "
        "월별 평균은 유효일이 남은 달에 한해 계산했다. 8·9월은 입차 절단으로 평균에서 빠졌다. "
        "Phase 3에서 요일×시간대 평균을 기준 모델로 삼고, 각 월의 표본 수 차이를 고려해 오차를 비교한다.", "",
        "![시간대·요일별 점유와 평일·주말 비교](figures/03_parking_patterns.png)", "",
        "![일별·월별 주차 점유와 무효 구간](figures/04_monthly_parking.png)",
    ]


def performance_section(performance: pd.DataFrame) -> list[str]:
    classified = performance.dropna(subset=["performance_group"])
    dates = classified.drop_duplicates("date")["performance_group"].value_counts()
    strata, sample_size, difference = matched_performance_gap(classified)
    adjusted = (
        f"두 그룹이 모두 있는 월×요일×시각 조합 {strata:,}개에서 각 조합의 작은 쪽 표본 수를 가중치로 쓰면 "
        f"공연 기록 있음 날짜의 점유 차이는 **{number(difference)}대**다. 그룹당 가중 표본 수는 {sample_size:,}시간이다."
        if difference is not None else "두 그룹이 동시에 관측된 월×요일×시각 조합이 없어 조건을 맞춘 차이는 산출하지 못했다."
    )
    profile = classified.groupby(["hour", "performance_group"])["parking_occupancy"].mean().unstack().reindex(columns=PERFORMANCE_GROUPS)
    hourly_gap = (profile[PERFORMANCE_GROUPS[0]] - profile[PERFORMANCE_GROUPS[1]]).dropna()
    hourly_summary = []
    if not hourly_gap.empty:
        hourly_summary.append(
            f"조건을 맞추기 전의 시간대별 차이는 {hourly_gap.idxmin():02d}시 {number(hourly_gap.min(), 0)}대에서 "
            f"{hourly_gap.idxmax():02d}시 {number(hourly_gap.max(), 0)}대까지 나타났다."
        )
    return [
        "## 3. 공연 기록과 주차 점유", "",
        f"유효일 중 공연 기록 있음 **{dates.get(PERFORMANCE_GROUPS[0], 0)}일**, 공연 기록 없음 **{dates.get(PERFORMANCE_GROUPS[1], 0)}일**이다. "
        f"A가 하루 종일 비어 분류할 수 없는 날은 {performance['date'].nunique() - dates.sum()}일이었다. "
        "분류한 날짜의 주차 비교에는 B에서 계산한 24시간을 사용했다.", "",
        *describe_groups(classified, "performance_group"), "",
        adjusted, *hourly_summary, "",
        "A에 일부 시각이 빠져 있으므로 공연 기록 없음 날짜에도 실제 공연이 있었을 수 있다. "
        "비교 결과에는 일정·계절·공휴일 등 남은 차이가 포함될 수 있다. Phase 3 기본 입력에는 사전 확인된 일정을 확보한 뒤 공연 정보를 넣고, A의 사후 표시는 별도 실험에서만 검토한다.", "",
        "![공연 기록 유무 날짜의 점유 패턴 비교](figures/05_performance_records.png)",
    ]


def weather_section(valid: pd.DataFrame) -> list[str]:
    lines = [
        "## 4. 기상과 주차 점유", "",
        "유효시간의 주차 점유와 서울 ASOS 108 기상값을 비교했다. 피어슨 상관은 변수별 두 값이 모두 있는 시간으로 계산했다.", "",
        "| 변수 | 비교 시간 | 피어슨 r | 시간대 평균을 뺀 피어슨 r |", "|---|---:|---:|---:|",
    ]
    for key, (label, _) in WEATHER_COLUMNS.items():
        paired = valid[[key, "parking_occupancy", "hour"]].dropna()
        values = paired[[key, "parking_occupancy"]]
        residuals = values - paired.groupby("hour")[[key, "parking_occupancy"]].transform("mean")
        lines.append(f"| {label} | {len(paired):,} | {number(values[key].corr(values['parking_occupancy']), 2)} | "
                     f"{number(residuals[key].corr(residuals['parking_occupancy']), 2)} |")
    rain = valid.assign(rain_group=valid["precipitation_category"].map(RAIN_GROUPS)).dropna(subset=["rain_group"])
    lines.extend([
        "", *describe_groups(rain, "rain_group"), "",
        "일사와 점유는 모두 시간대의 영향을 받는다. 시간대 평균을 뺀 상관에도 요일·계절 등은 남아 있다. "
        "강수량 공란은 0.0 기록과 구분했고, 공란은 수치 상관에서 빠졌다. Phase 3에서는 기상 변수 추가 효과를 같은 기간에서 비교하고, 실제 예측 시에는 사용할 수 있는 예보 시각을 기준으로 입력한다.", "",
        "![기상 변수와 주차 점유](figures/06_weather_parking.png)", "",
        "![기상과 주차 점유의 상관계수](figures/07_weather_correlations.png)",
    ])
    return lines


def traffic_section(valid: pd.DataFrame, traffic: TrafficStats) -> list[str]:
    hourly = valid.groupby("hour")[["entries", "exits"]].mean()
    q1, median, q3 = traffic.duration_quantiles((0.25, 0.5, 0.75))
    entry_gate, entry_count = traffic.entry_gates.most_common(1)[0]
    exit_gate, exit_count = traffic.exit_gates.most_common(1)[0]
    return [
        "## 5. 입차·출차 흐름, 체류시간, 게이트", "",
        f"유효 {valid['date'].nunique()}일의 시간대 평균 입차 피크는 **{hourly['entries'].idxmax():02d}시({hourly['entries'].max():,.0f}대)**, "
        f"평균 출차 피크는 **{hourly['exits'].idxmax():02d}시({hourly['exits'].max():,.0f}대)**다. "
        f"시간축에서 집계한 유효일 입차는 {int(valid['entries'].sum()):,}건, 출차는 {int(valid['exits'].sum()):,}건이다.", "",
        f"유효일에 들어온 차량 중 **0초 초과~24시간 이하** {traffic.dwell_seconds.total():,}건의 체류시간 중앙값은 **{median:,.1f}분**"
        f"(25~75백분위 {q1:,.1f}~{q3:,.1f}분)이다. 음수 {traffic.excluded_dwell['negative']:,}건, 0초 "
        f"{traffic.excluded_dwell['zero']:,}건, 24시간 초과 {traffic.excluded_dwell['over_24h']:,}건은 체류시간 분포에서 제외했다. "
        "체류시간은 입차일 기준으로 분류했다.", "",
        f"게이트 비중은 입차·출차 각각의 유효일 기록을 분모로 계산했다. 최다 기록은 입구 {len(traffic.entry_gates)}종 중 "
        f"`{entry_gate}`({entry_count / traffic.entry_gates.total():.1%}), 출구·장비 {len(traffic.exit_gates)}종 중 "
        f"`{exit_gate}`({exit_count / traffic.exit_gates.total():.1%})였다. "
        "입출차 흐름은 예측 오류가 몰리는 시간대와 보조 목표인 입차량을 검토하는 데 사용한다.", "",
        "![입출차 흐름과 체류시간 분포](figures/08_vehicle_flow.png)", "",
        "![입차·출차 게이트별 기록 비중](figures/09_vehicle_gates.png)",
    ]


def write_report(path: Path, hourly: pd.DataFrame, valid: pd.DataFrame, traffic: TrafficStats) -> None:
    sections = [
        [f"# {YEAR} 올림픽공원 주차 수요 탐색적 분석", "", "Phase 2 · Phase 1 통합 CSV와 차량별 입출차 원본 사용"],
        quality_section(hourly, valid), parking_section(hourly, valid), performance_section(valid),
        weather_section(valid), traffic_section(valid, traffic),
        [
            "## 6. Phase 3 입력 후보", "",
            "| 과거 주차 점유 시차 | 양쪽 모두 유효한 시간 쌍 | 피어슨 r |", "|---|---:|---:|",
            *(f"| {lag}시간 | {count:,} | {number(value, 2)} |" for lag, count, value in lag_correlations(hourly)), "",
            "- **기본 후보** · 시각·요일·주말 여부, 직전 시간과 전날·전주 같은 시간의 주차 점유. 시간축에서 실제 시각 차이로 계산한다.",
            "- **추가 검증 후보** · 기온·습도·풍속·강수 구분·일사. 예측에 쓰는 시점의 예보 가능 여부와 변수 추가 효과를 확인한다.",
            "- **일정 확인 후 검토** · 공연장·공연 시작 시각 등 미리 공지되는 일정. 방문객 환산치와 사후 관람객 수는 입력 후보에서 제외한다.",
            "", "시차 상관은 유효시간의 기술통계다. Phase 3에서는 시간순으로 분할하고 동일 테스트 구간에서 직전시간·전일·요일×시간대 기준 모델과 비교한다.",
        ],
    ]
    path.write_text("\n\n".join("\n".join(section) for section in sections) + "\n", encoding="utf-8")


def run(root: Path = PROJECT_ROOT) -> None:
    from .eda_figures import write_figures

    hourly = load_hourly(root / MERGED_CSV)
    valid = mark_performance_days(hourly.loc[hourly["day_validity"].eq("valid")])
    if valid.empty:
        raise ValueError("Phase 1 데이터에 분석 가능한 유효일이 없습니다.")
    print(f"유효일 {valid['date'].nunique():,}일 · {len(valid):,}시간. 차량 원본을 집계합니다.", flush=True)
    traffic = vehicle_statistics(find_source(root, "B"), set(valid["date"].dt.date))
    if (traffic.entry_gates.total(), traffic.exit_gates.total()) != (valid["entries"].sum(), valid["exits"].sum()):
        raise ValueError("B 원본에서 다시 센 유효일 입출차량이 Phase 1 집계와 다릅니다.")
    if traffic.dwell_seconds.total() + traffic.excluded_dwell.total() != traffic.entry_gates.total():
        raise ValueError("유효일 체류시간 분류 합계가 입차 합계와 다릅니다.")
    reports = root / "reports"
    figures = reports / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".eda-", dir=reports.resolve()) as temporary:
        staging = Path(temporary)
        write_figures(staging, hourly, valid, traffic)
        write_report(staging / "eda.md", hourly, valid, traffic)
        for image in sorted(staging.glob("*.png")):
            os.replace(image, figures / image.name)
        os.replace(staging / "eda.md", reports / "eda.md")
    print(reports / "eda.md")
    print(figures)


if __name__ == "__main__":
    run()
