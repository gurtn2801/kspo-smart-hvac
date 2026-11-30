"""Phase 2 보고서에서 사용하는 정적 그래프."""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.font_manager as fonts
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter, StrMethodFormatter

from .config import WEEKDAYS, YEAR
from .eda import (
    DAY_GROUPS, DURATION_EDGES, MISSING_COLUMNS, PERFORMANCE_GROUPS, RAIN_GROUPS,
    STATUS_ORDER, WEATHER_COLUMNS, TrafficStats, correlation_variables, monthly_day_counts,
)

INK = "#182839"
MUTED = "#4B6074"
BLUE = "#245B91"
TEAL = "#207F77"
ORANGE = "#BD692B"
STATUS_COLORS = {"valid": "#3E7E91", "caution": "#EDC17C", "invalid": "#C2C7CF"}
STATUS_LABELS = {"valid": "유효", "caution": "주의", "invalid": "무효"}
GROUP_COLORS = (BLUE, ORANGE, TEAL)
HOUR_TICKS = list(range(0, 24, 3)) + [23]


def configure_style() -> None:
    malgun = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "malgun.ttf"
    if malgun.is_file():
        fonts.fontManager.addfont(str(malgun))
    installed = {font.name for font in fonts.fontManager.ttflist}
    families = [name for name in ("Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "Noto Sans KR", "NanumGothic") if name in installed]
    if not families:
        raise RuntimeError("그래프를 읽을 수 있도록 맑은 고딕 또는 Noto Sans CJK KR 한글 글꼴을 설치하세요.")
    plt.rcParams.update({
        "font.family": [families[0], "DejaVu Sans"], "font.size": 10,
        "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.labelcolor": MUTED, "axes.edgecolor": "#C6D3DD", "axes.spines.top": False,
        "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "grid.color": "#DFE7EC", "grid.linewidth": 0.7,
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def titled(figure, title: str) -> None:
    figure.suptitle(title, x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)


def save(figure, directory: Path, name: str) -> None:
    try:
        figure.savefig(directory / name, dpi=155)
    finally:
        plt.close(figure)


def hour_axis(ax, ylabel: str) -> None:
    ax.set(xlim=(0, 23), xticks=HOUR_TICKS, xlabel="시각 (KST)", ylabel=ylabel)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y")


def month_axis(ax) -> None:
    months = pd.date_range(f"{YEAR}-01-01", periods=12, freq="MS")
    ax.set_xticks(months, [f"{month}월" for month in range(1, 13)])


def date_spans(days: pd.DataFrame):
    for _, group in days.groupby(days["day_validity"].ne(days["day_validity"].shift()).cumsum()):
        yield group["date"].iloc[0], group["date"].iloc[-1] + pd.Timedelta(days=1), group["day_validity"].iloc[0]


def quality_figure(directory: Path, hourly: pd.DataFrame, valid: pd.DataFrame) -> None:
    figure, (coverage, missing) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    titled(figure, "2025년 주차 데이터 품질")
    monthly = monthly_day_counts(hourly)
    monthly = monthly.div(monthly.sum(axis=1), axis=0)
    bottom = np.zeros(len(monthly))
    for status in STATUS_ORDER:
        coverage.bar(monthly.index, monthly[status], bottom=bottom, width=0.76, color=STATUS_COLORS[status], label=STATUS_LABELS[status])
        bottom += monthly[status].to_numpy()
    coverage.set(title="월별 유효일 비율", xticks=np.arange(1, 13), xlabel="월", ylim=(0, 1.12), yticks=np.linspace(0, 1, 6))
    coverage.yaxis.set_major_formatter(PercentFormatter(1))
    coverage.legend(ncol=3, loc="upper right")
    rates = valid[list(MISSING_COLUMNS)].isna().mean().rename(index=MISSING_COLUMNS).sort_values()
    missing.barh(rates.index, rates, color=BLUE, height=0.53)
    for i, rate in enumerate(rates):
        missing.text(rate + 0.018, i, f"{rate:.1%}", va="center", fontsize=9)
    missing.set(title="유효시간에서 변수별 공란 비율", xlabel="유효시간 대비", xlim=(0, 1))
    missing.xaxis.set_major_formatter(PercentFormatter(1))
    save(figure, directory, "01_data_quality.png")


def coverage_figure(directory: Path, hourly: pd.DataFrame) -> None:
    figure, axes = plt.subplots(3, 1, figsize=(13, 5.8), sharex=True, height_ratios=[3, 3, 0.6], layout="constrained")
    titled(figure, "날짜와 시각별 원본 확보 현황")
    days = hourly.drop_duplicates("date")
    days_range = mdates.date2num([days["date"].iloc[0], days["date"].iloc[-1] + pd.Timedelta(days=1)])
    for ax, column, label in zip(axes, ("in_dataset_A", "in_dataset_D"), ("A · 시간별 연계데이터", "D · ASOS 서울 108")):
        grid = hourly.pivot(index="hour", columns="date", values=column)
        ax.imshow(grid, interpolation="nearest", aspect="auto", origin="upper", vmin=0, vmax=1,
                  extent=(*days_range, 23.5, -0.5), cmap=ListedColormap(["#C9732D", "#E4EFF3"]))
        for start, end, status in date_spans(days):
            if status == "invalid":
                ax.axvspan(start, end, color="#6C7580", alpha=0.27, linewidth=0)
        ax.set(title=label, ylabel="시각", yticks=[0, 6, 12, 18, 23])
    status_codes = days["day_validity"].map(dict(zip(STATUS_ORDER, range(3))))
    axes[2].imshow([status_codes.to_numpy()], aspect="auto", interpolation="nearest", vmin=0, vmax=2,
                   extent=(*days_range, 0, 1), cmap=ListedColormap(list(STATUS_COLORS.values())))
    axes[2].set(title="일자 품질", yticks=[], xlim=days_range)
    month_axis(axes[2])
    axes[2].legend(handles=[Patch(color=STATUS_COLORS[key], label=STATUS_LABELS[key]) for key in STATUS_ORDER],
                   ncol=3, loc="upper right", bbox_to_anchor=(1, 2.35))
    axes[0].legend(handles=[Patch(color="#E4EFF3", label="원본 행 있음"), Patch(color="#C9732D", label="원본 행 없음")],
                   ncol=2, loc="upper right", bbox_to_anchor=(1, 1.3))
    save(figure, directory, "02_hourly_coverage.png")


def group_boxes(ax, frame: pd.DataFrame, column: str, labels: tuple[str, ...]) -> None:
    series = [frame.loc[frame[column].eq(label), "parking_occupancy"] for label in labels]
    boxes = ax.boxplot(series, tick_labels=labels, widths=0.55, patch_artist=True,
                       showmeans=True, meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 5},
                       medianprops={"color": INK, "linewidth": 1.6}, flierprops={"markersize": 2.2, "alpha": 0.3})
    for patch, color in zip(boxes["boxes"], GROUP_COLORS):
        patch.set(facecolor=color, alpha=0.52, edgecolor=color)
    ax.set_ylabel("점유 (대)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y")


def parking_figure(directory: Path, valid: pd.DataFrame) -> None:
    figure, ((hours, weekdays), (heatmap, weekend)) = plt.subplots(2, 2, figsize=(12, 8.1), layout="constrained")
    titled(figure, "시간대와 요일에 따른 주차 점유")
    per_hour = valid.groupby("hour")["parking_occupancy"].agg(["mean", "median"])
    hours.plot(per_hour.index, per_hour["mean"], color=BLUE, linewidth=2.4, label="평균")
    hours.plot(per_hour.index, per_hour["median"], color=ORANGE, linestyle="--", linewidth=1.7, label="중앙값")
    hours.set_title("시간대별 평균과 중앙값")
    hour_axis(hours, "점유 (대)")
    hours.legend()
    per_weekday = valid.groupby("weekday_number")["parking_occupancy"].mean().reindex(range(7))
    weekdays.bar(list(WEEKDAYS), per_weekday, color=[BLUE] * 5 + [ORANGE] * 2, width=0.68)
    weekdays.set(title="요일별 평균 점유", ylabel="점유 (대)")
    weekdays.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    weekdays.grid(axis="y")
    grid = valid.pivot_table(index="weekday_number", columns="hour", values="parking_occupancy").reindex(range(7))
    image = heatmap.imshow(grid, aspect="auto", interpolation="nearest", cmap="YlGnBu")
    heatmap.set(title="요일 × 시각 평균 점유 (대)", xticks=HOUR_TICKS, yticks=range(7), yticklabels=list(WEEKDAYS), xlabel="시각 (KST)")
    figure.colorbar(image, ax=heatmap, format=StrMethodFormatter("{x:,.0f}"), fraction=0.048, pad=0.025)
    weekend.set_title("평일·주말 점유 분포")
    group_boxes(weekend, valid, "day_group", DAY_GROUPS)
    save(figure, directory, "03_parking_patterns.png")


def monthly_figure(directory: Path, hourly: pd.DataFrame, valid: pd.DataFrame) -> None:
    figure, ax = plt.subplots(figsize=(12.5, 4.8), layout="constrained")
    titled(figure, "연간 일별 주차 점유와 월평균")
    daily = hourly.groupby("date", as_index=False).agg(occupancy=("parking_occupancy", "mean"), day_validity=("day_validity", "first"))
    for start, end, status in date_spans(daily):
        if status == "invalid":
            ax.axvspan(start, end, color=STATUS_COLORS[status], linewidth=0, alpha=0.53)
    ax.plot(daily["date"], daily["occupancy"], color="#9BA7B3", linewidth=1.05, label="전체 일별 평균 · 원본 참고")
    valid_daily = daily["occupancy"].where(daily["day_validity"].eq("valid"))
    ax.plot(daily["date"], valid_daily, color=TEAL, linewidth=1.3, label="유효일 일별 평균")
    monthly = valid.groupby("month").agg(occupancy=("parking_occupancy", "mean"), midpoint=("date", "median"))
    ax.scatter(monthly["midpoint"], monthly["occupancy"], marker="o", color=BLUE, s=35, label="유효일 월평균", zorder=3)
    ax.set(ylabel="평균 점유 (대)", xlim=(daily["date"].iloc[0], daily["date"].iloc[-1] + pd.Timedelta(days=1)))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    month_axis(ax)
    ax.grid(axis="y")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles + [Patch(facecolor=STATUS_COLORS["invalid"], alpha=0.53)], labels + ["무효 구간"], ncol=4, loc="upper center")
    save(figure, directory, "04_monthly_parking.png")


def performance_figure(directory: Path, valid: pd.DataFrame) -> None:
    figure, (profile, mean, spread) = plt.subplots(1, 3, figsize=(14, 4.6), width_ratios=[1.5, 1, 1.15], layout="constrained")
    titled(figure, "공연 기록이 있는 날의 주차 패턴")
    for group, color in zip(PERFORMANCE_GROUPS, GROUP_COLORS):
        subset = valid[valid["performance_group"].eq(group)]
        hourly = subset.groupby("hour")["parking_occupancy"].mean()
        profile.plot(hourly.index, hourly, color=color, linewidth=2.25, label=f"{group} ({subset['date'].nunique()}일)")
    profile.set_title("시간대별 평균")
    hour_axis(profile, "점유 (대)")
    profile.legend(loc="upper left", fontsize=9)
    values = valid.groupby("performance_group")["parking_occupancy"].mean().reindex(PERFORMANCE_GROUPS)
    mean.bar(list(PERFORMANCE_GROUPS), values, color=GROUP_COLORS[:2], width=0.62)
    mean.set(title="그룹 평균", ylabel="점유 (대)")
    mean.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    mean.grid(axis="y")
    spread.set_title("시간별 점유 분포")
    group_boxes(spread, valid, "performance_group", PERFORMANCE_GROUPS)
    save(figure, directory, "05_performance_records.png")


def weather_figure(directory: Path, valid: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout="constrained")
    titled(figure, "기상과 주차 점유의 관계")
    for ax, key in zip(axes.flat, ("temperature", "humidity", "solar_radiation_raw")):
        label, unit = WEATHER_COLUMNS[key]
        points = valid[[key, "parking_occupancy"]].dropna()
        ax.scatter(points[key], points["parking_occupancy"], c=BLUE, alpha=0.15, s=8, linewidths=0)
        ax.set(title=f"{label} · {len(points):,}시간", xlabel=f"{label} ({unit})", ylabel="점유 (대)")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="y")
    rain = valid.assign(rain_group=valid["precipitation_category"].map(RAIN_GROUPS))
    axes[1, 1].set_title("강수 기록 상태별 점유 분포")
    group_boxes(axes[1, 1], rain, "rain_group", tuple(RAIN_GROUPS.values()))
    save(figure, directory, "06_weather_parking.png")


def correlation_figure(directory: Path, valid: pd.DataFrame) -> None:
    figure, ax = plt.subplots(figsize=(7.5, 6.2), layout="constrained")
    titled(figure, "주차 점유와 기상 변수의 피어슨 상관")
    correlations = correlation_variables(valid).corr(min_periods=2)
    image = ax.imshow(correlations, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set(xticks=range(len(correlations)), xticklabels=correlations.columns, yticks=range(len(correlations)), yticklabels=correlations.index)
    for row, values in enumerate(correlations.to_numpy()):
        for col, value in enumerate(values):
            ax.text(col, row, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center",
                    color="white" if abs(value) > 0.68 else INK, fontsize=10)
    ax.set_xlabel("두 변수 모두 관측된 시각을 사용")
    figure.colorbar(image, ax=ax, label="피어슨 r", fraction=0.045, pad=0.04)
    save(figure, directory, "07_weather_correlations.png")


def flow_figure(directory: Path, valid: pd.DataFrame, traffic: TrafficStats) -> None:
    figure, (flow, dwell) = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    titled(figure, "차량 입출차 흐름과 체류시간")
    per_hour = valid.groupby("hour")[["entries", "exits"]].mean()
    flow.plot(per_hour.index, per_hour["entries"], color=BLUE, linewidth=2.3, label="입차")
    flow.plot(per_hour.index, per_hour["exits"], color=ORANGE, linewidth=2.1, label="출차")
    flow.set_title("시간대별 평균 입차·출차량")
    hour_axis(flow, "대/시간")
    flow.legend()
    bins = np.asarray(traffic.duration_bins()) / traffic.dwell_seconds.total()
    limits = [f"{stop}분" if stop < 60 else f"{stop / 60:g}시간" for stop in DURATION_EDGES[1:]]
    dwell.bar(limits, bins, color=TEAL, width=0.70)
    dwell.tick_params(axis="x", rotation=38)
    dwell.yaxis.set_major_formatter(PercentFormatter(1))
    dwell.set(title="양수~24시간 체류 기록의 구간별 비중", xlabel="구간 상한 (직전 상한 초과, 표시 상한 이하)", ylabel="체류 기록 비중")
    dwell.grid(axis="y")
    save(figure, directory, "08_vehicle_flow.png")


def gates_figure(directory: Path, traffic: TrafficStats) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 7.3), layout="constrained", sharex=True)
    titled(figure, "게이트별 차량 기록 비중")
    for ax, counts, label, color in zip(axes, (traffic.entry_gates, traffic.exit_gates), ("입구", "출구·장비"), GROUP_COLORS):
        ordered = counts.most_common()[::-1]
        shares = [count / counts.total() for _, count in ordered]
        ax.barh([name for name, _ in ordered], shares, color=color, height=0.68)
        ax.set(title=f"{label} · {counts.total():,}건", xlabel="유효일 기록 중 비중")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x")
        for index, share in enumerate(shares):
            display = "<0.01%" if share < 0.00005 else f"{share:.2%}"
            ax.text(share + 0.0035, index, display, va="center", fontsize=8)
    axes[0].set_xlim(0, max(max(traffic.entry_gates.values()) / traffic.entry_gates.total(),
                          max(traffic.exit_gates.values()) / traffic.exit_gates.total()) + 0.045)
    save(figure, directory, "09_vehicle_gates.png")


def write_figures(directory: Path, hourly: pd.DataFrame, valid: pd.DataFrame, traffic: TrafficStats) -> None:
    configure_style()
    quality_figure(directory, hourly, valid)
    coverage_figure(directory, hourly)
    parking_figure(directory, valid)
    monthly_figure(directory, hourly, valid)
    performance_figure(directory, valid)
    weather_figure(directory, valid)
    correlation_figure(directory, valid)
    flow_figure(directory, valid, traffic)
    gates_figure(directory, traffic)
