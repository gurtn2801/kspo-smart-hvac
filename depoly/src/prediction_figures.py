"""Phase 3 성능·오차·중요도 그래프."""

from pathlib import Path

from .eda_figures import BLUE, INK, ORANGE, TEAL, configure_style, hour_axis, plt, save, titled

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter

from .features import TARGET
from .prediction import BASELINE_LABELS, PRIMARY_LABELS, Evaluation, error_groups, scores

FEATURE_LABELS = {
    "hour": "시각", "weekday_number": "요일", "month": "월", "is_weekend": "주말 여부", "is_holiday": "공휴일 여부",
    **{f"occupancy_lag_{lag}h": f"{lag}시간 전 점유" for lag in (1, 2, 3, 24, 168)},
}


def model_figure(directory: Path, test: pd.DataFrame, selected: str) -> None:
    figure, axes = plt.subplot_mosaic([["score", "scatter"], ["series", "series"]], figsize=(12, 7.8), layout="constrained")
    titled(figure, "1시간 뒤 주차 점유 예측 성능")
    measured = scores(test, PRIMARY_LABELS)
    names = list(PRIMARY_LABELS)
    bars = axes["score"].barh(list(PRIMARY_LABELS.values()), [measured[key].mae for key in names],
                              color=["#9DAFBE"] * 3 + [TEAL, BLUE], height=0.59)
    axes["score"].bar_label(bars, fmt="%.1f", padding=4, fontsize=9)
    axes["score"].set(title=f"공통 테스트 {len(test):,}시간", xlabel="평균 절대오차 (대)",
                      xlim=(0, max(value.mae for value in measured.values()) * 1.17))
    axes["score"].invert_yaxis()
    axes["score"].grid(axis="x")

    ax = axes["scatter"]
    focus = PRIMARY_LABELS[selected]
    max_stock = max(test[TARGET].max(), test[selected].max())
    ax.scatter(test[TARGET], test[selected], s=12, color=TEAL, alpha=0.32, linewidths=0, label=focus)
    ax.plot([0, max_stock], [0, max_stock], color="#8299AD", linestyle="--", linewidth=1, label="실제 = 예측")
    ax.set(title="실제와 예측 비교", xlabel="실제 (대)", ylabel="예측 (대)", xlim=(0, max_stock * 1.04), ylim=(0, max_stock * 1.04))
    ax.legend(loc="upper left", fontsize=9)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))

    ax = axes["series"]
    week = pd.date_range(test.index[0], periods=24 * 7, freq="h")
    profile = test.reindex(week)
    ax.plot(week, profile[TARGET], color=INK, linewidth=1.7, label="실제")
    ax.plot(week, profile[selected], color=TEAL, linewidth=1.4, linestyle="--", label=focus)
    ax.set(title="테스트 시작 후 7일", xlabel="목표 시간대 시작 시각 (KST)", ylabel="점유 (대)")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y")
    ax.legend(ncol=2, loc="upper right")
    save(figure, directory, "10_prediction_models.png")


def error_figure(directory: Path, test: pd.DataFrame) -> None:
    figure, (hourly, performance) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    titled(figure, "테스트 오차가 큰 시간대")
    base_scores = scores(test, BASELINE_LABELS)
    baseline = min(base_scores, key=lambda key: base_scores[key].mae)
    compare = ("random_forest", "xgboost", baseline)
    colors = (TEAL, BLUE, ORANGE)
    by_hour = error_groups(test, "hour", compare)
    for model, color in zip(compare, colors):
        hourly.plot(by_hour.index, by_hour[model], linewidth=2, color=color, label=PRIMARY_LABELS[model])
    hourly.set_title("시간대별 MAE")
    hour_axis(hourly, "평균 절대오차 (대)")
    hourly.legend()
    by_record = error_groups(test, "performance", compare)
    x = np.arange(len(by_record))
    for shift, model, color in zip((-0.22, 0, 0.22), compare, colors):
        performance.bar(x + shift, by_record[model], color=color, width=0.20, label=PRIMARY_LABELS[model])
    performance.set(title="목표 시각의 공연 기록별 MAE", ylabel="평균 절대오차 (대)")
    performance.set_xticks(x, [f"{group}\n{n:,}시간" for group, n in by_record["hours"].items()])
    performance.grid(axis="y")
    performance.legend()
    save(figure, directory, "11_prediction_errors.png")


def importance_figure(directory: Path, importance: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5.6), layout="constrained", sharex=True)
    titled(figure, "검증 구간의 입력 변수 중요도")
    for ax, model, color in zip(axes, ("random_forest", "xgboost"), (TEAL, BLUE)):
        ordered = importance.loc[importance["model"].eq(model)].sort_values("mean")
        ax.barh(ordered["feature"].map(FEATURE_LABELS), ordered["mean"], xerr=ordered["std"], color=color, height=0.62,
                error_kw={"ecolor": INK, "capsize": 3, "elinewidth": 1})
        ax.axvline(0, color="#8299AD", linewidth=0.9)
        ax.set(title=PRIMARY_LABELS[model], xlabel="검증 MAE 증가 (대) · 8회 평균 ± 표준편차")
        ax.grid(axis="x")
    save(figure, directory, "12_prediction_features.png")


def write_figures(directory: Path, evaluation: Evaluation) -> None:
    configure_style()
    ranking = scores(evaluation.validation, PRIMARY_LABELS)
    selected = min(ranking, key=lambda key: ranking[key].mae)
    model_figure(directory, evaluation.test, selected)
    error_figure(directory, evaluation.test)
    importance_figure(directory, evaluation.importance)
