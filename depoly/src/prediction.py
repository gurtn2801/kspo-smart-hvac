"""`python -m src.prediction`로 다음 시간 주차 점유 모델을 학습·평가한다."""

import json
import os
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from .config import MERGED_CSV, PROJECT_ROOT, TIME_ZONE
from .data_loader import load_hourly
from .features import FEATURE_SETS, PERIODS, TARGET, build_features, split_hours

SEED = 42
PREDICTIONS_CSV = Path("data/processed/parking_predictions_2025.csv")
PREDICTION_REPORT = Path("reports/prediction.md")
MODEL_METADATA = Path("models/prediction_metadata.json")
FIGURES = Path("reports/figures")
BASELINE_LABELS = {
    "persistence": "직전 시간", "previous_day": "전날 같은 시간", "weekday_hour_mean": "요일×시간 평균",
}
MODEL_LABELS = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
PRIMARY_LABELS = {**BASELINE_LABELS, **MODEL_LABELS}
VARIANT_LABELS = {"base": "달력·과거 주차", "weather": "기본 + 직전 기상", "weather_performance": "기상 + 직전 공연 표시"}
SEARCH = {
    "random_forest": (
        {"n_estimators": 160, "max_depth": 8, "min_samples_leaf": 4},
        {"n_estimators": 160, "max_depth": 13, "min_samples_leaf": 3},
        {"n_estimators": 160, "max_depth": None, "min_samples_leaf": 2},
    ),
    "xgboost": (
        {"n_estimators": 160, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5},
        {"n_estimators": 240, "max_depth": 4, "learning_rate": 0.05, "min_child_weight": 5},
        {"n_estimators": 280, "max_depth": 5, "learning_rate": 0.04, "min_child_weight": 5},
    ),
}


@dataclass(frozen=True)
class Metrics:
    mae: float
    rmse: float
    r2: float
    wape: float


@dataclass
class Evaluation:
    validation: pd.DataFrame
    test: pd.DataFrame
    models: dict
    parameters: dict
    validation_search: dict
    importance: pd.DataFrame
    baseline_means: pd.Series
    baseline_fallback: float


def metrics(actual, predicted) -> Metrics:
    absolute_total = np.abs(np.asarray(actual)).sum()
    mae = mean_absolute_error(actual, predicted)
    return Metrics(mae, float(np.sqrt(mean_squared_error(actual, predicted))), r2_score(actual, predicted),
                   mae * len(actual) / absolute_total if absolute_total else np.nan)


def model_name(algorithm: str, variant: str) -> str:
    return algorithm if variant == "base" else f"{algorithm}_{variant}"


def prediction_frame(frame: pd.DataFrame, means: pd.Series, fallback: float) -> pd.DataFrame:
    results = frame[[TARGET, "observed_performance_at_target"]].copy()
    results.insert(0, "origin_hour", frame.index - pd.Timedelta(hours=1))
    results["persistence"] = frame["occupancy_lag_1h"]
    results["previous_day"] = frame["occupancy_lag_24h"]
    keys = pd.MultiIndex.from_frame(frame[["weekday_number", "hour"]])
    results["weekday_hour_mean"] = means.reindex(keys).fillna(fallback).to_numpy()
    return results


def train_model(algorithm: str, params: dict, train: pd.DataFrame, variant: str):
    if algorithm == "random_forest":
        model = RandomForestRegressor(**params, random_state=SEED, n_jobs=2)
    else:
        model = XGBRegressor(**params, objective="reg:squarederror", tree_method="hist", random_state=SEED, n_jobs=2)
    pipeline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), model)
    return pipeline.fit(train[list(FEATURE_SETS[variant])], train[TARGET])


def validate_candidates(algorithm: str, train: pd.DataFrame, validation: pd.DataFrame) -> tuple[object, dict, list[tuple[dict, float]]]:
    candidates = []
    columns = list(FEATURE_SETS["base"])
    for params in SEARCH[algorithm]:
        pipeline = train_model(algorithm, params, train, "base")
        mae = mean_absolute_error(validation[TARGET], pipeline.predict(validation[columns]))
        candidates.append((mae, params, pipeline))
    _, chosen_params, chosen = min(candidates, key=lambda candidate: candidate[0])
    return chosen, chosen_params, [(params, mae) for mae, params, _ in candidates]


def evaluate(groups: dict[str, pd.DataFrame]) -> Evaluation:
    train, validation, test = (groups[name] for name in ("train", "validation", "test"))
    baseline_means = train.groupby(["weekday_number", "hour"])[TARGET].mean()
    fallback = float(train[TARGET].mean())
    valid_predictions = prediction_frame(validation, baseline_means, fallback)
    test_predictions = prediction_frame(test, baseline_means, fallback)
    models, parameters, tuning = {}, {}, {}

    for algorithm, label in MODEL_LABELS.items():
        print(f"{label} · 검증 구간에서 MAE로 후보를 비교합니다.", flush=True)
        base, params, candidates = validate_candidates(algorithm, train, validation)
        models[algorithm] = base
        parameters[algorithm] = params
        tuning[algorithm] = candidates
        for variant, selected_columns in FEATURE_SETS.items():
            candidate = base if variant == "base" else train_model(algorithm, params, train, variant)
            name = model_name(algorithm, variant)
            columns = list(selected_columns)
            valid_predictions[name] = candidate.predict(validation[columns])
            test_predictions[name] = candidate.predict(test[columns])

    columns = list(FEATURE_SETS["base"])
    ranks = []
    for algorithm, model in models.items():
        importance = permutation_importance(model, validation[columns], validation[TARGET],
                                            scoring="neg_mean_absolute_error", n_repeats=8, random_state=SEED, n_jobs=1)
        ranks.append(pd.DataFrame({"model": algorithm, "feature": columns,
                                   "mean": importance.importances_mean, "std": importance.importances_std}))
    ranks = pd.concat(ranks, ignore_index=True)
    return Evaluation(valid_predictions, test_predictions, models, parameters, tuning, ranks, baseline_means, fallback)


def scores(results: pd.DataFrame, labels) -> dict[str, Metrics]:
    return {key: metrics(results[TARGET], results[key]) for key in labels}


def error_groups(results: pd.DataFrame, by: str, models: tuple[str, ...]) -> pd.DataFrame:
    errors = results[list(models)].sub(results[TARGET], axis=0).abs()
    if by == "hour":
        groups = results.index.hour
    else:
        groups = results["observed_performance_at_target"].map({1: "공연 기록 있음", 0: "공연 기록 없음"}).fillna("A 미기록")
    aggregate = errors.groupby(groups).mean()
    aggregate.insert(0, "hours", errors.groupby(groups).size())
    return aggregate


def write_report(path: Path, evaluation: Evaluation, groups: dict[str, pd.DataFrame], candidates: dict[str, int]) -> None:
    validation, test = evaluation.validation, evaluation.test
    val_scores, test_scores = scores(validation, PRIMARY_LABELS), scores(test, PRIMARY_LABELS)
    chosen = min(val_scores, key=lambda key: val_scores[key].mae)
    best_baseline = min(BASELINE_LABELS, key=lambda key: test_scores[key].mae)
    best_test = min(test_scores, key=lambda key: test_scores[key].mae)
    compare = (test_scores[best_baseline].mae - test_scores["xgboost"].mae) / test_scores[best_baseline].mae
    compared = (*MODEL_LABELS, best_baseline)
    hour = error_groups(test, "hour", compared)
    performance = error_groups(test, "performance", compared)
    evaluation_lines = [
        "| 모델 | 검증 MAE | 테스트 MAE | 테스트 RMSE | 테스트 R² | 테스트 WAPE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in PRIMARY_LABELS.items():
        value = test_scores[key]
        evaluation_lines.append(f"| {label} | {val_scores[key].mae:,.1f} | {value.mae:,.1f} | {value.rmse:,.1f} | {value.r2:.3f} | {value.wape:.1%} |")

    lines = [
        "# 1시간 뒤 올림픽공원 주차 점유 예측", "",
        "## 1. 입력과 시간 분할", "",
        "Phase 1에서 만든 시간별 통합 CSV와 [데이터 사전](data_dictionary.md)을 사용했다. 주차 점유는 시간 구간 끝의 차량 수다. "
        "직전 구간이 끝난 직후 다음 구간 끝의 점유대수를 예측했다. CSV의 `origin_hour`는 마지막 주차 관측 구간 시작 라벨이고, `target_hour`는 예측 구간 시작 라벨이다. 모든 시각은 KST다.", "",
        "| 구간 | 대상 날짜 | 유효 목표 시간 | 공통 평가 조건 충족 | 제외 시간 |", "|---|---|---:|---:|---:|",
    ]
    for key, label in (("train", "학습"), ("validation", "검증"), ("test", "테스트")):
        start, end = PERIODS[key]
        inclusive_end = (pd.Timestamp(end) - pd.Timedelta(days=1)).date()
        size = len(groups[key])
        lines.append(f"| {label} | {start}~{inclusive_end} | {candidates[key]:,} | {size:,} | {candidates[key] - size:,} |")
    lines.extend([
        "", "목표와 이력이 유효일인 시각을 사용했다. 직전 1시간과 24시간 값이 모두 있어야 평가에 포함했다. "
        "그 외 시차의 공란은 학습 중앙값과 공란 표시로 처리했다. 표의 제외 시간은 유효 목표 시간 중 직전 값 또는 전날 값이 없는 경우다.", "",
        "기본 모델 입력은 목표 시각의 시·요일·월·주말·공휴일, 과거 1·2·3·24·168시간 점유다. 공휴일은 자료 A에 표시된 사전 고정 달력 날짜를 사용했다. "
        "시차는 필터링 전 시간축에서 실제 시각 차이로 만들고, 주의·무효일의 이력을 공란 처리했다.", "",
        "## 2. 기준 모델과 평가", "",
        "직전 시간, 전날 같은 시간, 학습 구간의 요일×시각 평균을 기준으로 썼다. Random Forest와 XGBoost는 검증 MAE로 설정을 골랐고, "
        "보정값과 모형은 학습 구간으로만 맞췄다. 표의 모든 모델은 같은 테스트 시각을 공유한다. MAE·RMSE 단위는 대이고, WAPE는 절대오차 합을 실제 점유 합으로 나눴다.", "",
        *evaluation_lines, "",
        f"검증 MAE로 고른 기본 예측기는 **{PRIMARY_LABELS[chosen]}**다. 테스트 MAE 최저는 **{PRIMARY_LABELS[best_test]}** "
        f"({test_scores[best_test].mae:,.1f}대)다. XGBoost와 테스트 최저 기준 모델인 {PRIMARY_LABELS[best_baseline]} 사이의 MAE 변화는 "
        f"**{abs(compare):.1%} {'감소' if compare >= 0 else '증가'}**였다.", "",
        "![모델 성능과 실제·예측 비교](figures/10_prediction_models.png)", "",
        "| 알고리즘 | 검증 MAE | 설정 |", "|---|---:|---|",
    ])
    for key, candidates_for_model in evaluation.validation_search.items():
        for params, mae in candidates_for_model:
            suffix = " **선택**" if params == evaluation.parameters[key] else ""
            lines.append(f"| {MODEL_LABELS[key]} | {mae:,.1f} | `{json.dumps(params)}`{suffix} |")
    lines.extend([
        "", "## 3. 오차 분석", "",
        "| 모델 | 평균 부호 오차(예측−실제) | 절대오차 90백분위 | MAE 최고 시간대 |",
        "|---|---:|---:|---|",
    ])
    for algorithm, label in MODEL_LABELS.items():
        error = test[algorithm] - test[TARGET]
        lines.append(f"| {label} | {error.mean():+,.1f}대 | {error.abs().quantile(0.9):,.1f}대 | "
                     f"{hour[algorithm].idxmax():02d}시 ({hour[algorithm].max():,.1f}대) |")
    lines.extend(["", "| 목표 시각의 공연 기록 | 평가 시간 | Random Forest MAE | XGBoost MAE | 최저 기준 모델 MAE |",
                  "|---|---:|---:|---:|---:|"])
    for key, row in performance.iterrows():
        lines.append(f"| {key} | {int(row['hours']):,} | {row['random_forest']:,.1f} | {row['xgboost']:,.1f} | {row[best_baseline]:,.1f} |")
    error = test[chosen] - test[TARGET]
    lines.extend(["", f"| {PRIMARY_LABELS[chosen]} 절대오차 상위 시각 | 실제(대) | 예측(대) | 예측−실제(대) |", "|---|---:|---:|---:|"])
    for stamp in error.abs().nlargest(5).index:
        lines.append(f"| {stamp:%Y-%m-%d %H:%M} | {test.at[stamp, TARGET]:,.0f} | {test.at[stamp, chosen]:,.1f} | {error.at[stamp]:+,.1f} |")
    lines.extend([
        "", "공연 기록 유무는 예측 오차 그룹을 나누는 사후 진단에 사용했다. A 미기록 시각은 독립 그룹으로 집계했다. "
        "공연 표시가 없는 시간에는 미기록 공연이 포함될 수 있다.", "",
        "![시간대 및 공연 기록별 오차](figures/11_prediction_errors.png)", "",
        "## 4. 기상·공연 정보 추가 실험", "",
        "알고리즘별 기본 모델의 설정을 유지해 입력만 바꿨다. 기상은 직전 구간의 ASOS 관측값과 강수 기록 상태를 사용한 과거자료 실험이다. "
        "목표 시간의 기상 관측값은 피처에 포함되지 않는다. 실제 운영에서는 예측 시점에 확보한 관측·예보를 연결해야 하며, 이 실험은 예보값의 효과를 측정하지 않는다.", "",
        "공연 비교는 직전 시간의 사후 A 공연 표시만 기상 모델에 추가한 별도 실험이다. 검증된 공연 일정 또는 기록 공개 시각이 확보되기 전까지 운영 입력의 가용성은 확인할 수 없다.", "",
        "| 모델 | 입력 | 검증 MAE | 테스트 MAE | 직전 구성 대비 테스트 MAE 차이 | 테스트 RMSE | 테스트 R² |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for algorithm, label in MODEL_LABELS.items():
        prior = None
        for variant, variant_label in VARIANT_LABELS.items():
            key = model_name(algorithm, variant)
            val = metrics(validation[TARGET], validation[key])
            measured = metrics(test[TARGET], test[key])
            delta = "—" if prior is None else f"{measured.mae - prior:+,.1f}"
            lines.append(f"| {label} | {variant_label} | {val.mae:,.1f} | {measured.mae:,.1f} | {delta} | {measured.rmse:,.1f} | {measured.r2:.3f} |")
            prior = measured.mae

    lines.extend([
        "", "## 5. 변수 중요도와 보조 지표", "",
        "기본 Random Forest와 XGBoost를 고정하고 검증 구간에서 변수 하나씩 8회 섞어 MAE 변화를 계산했다. 값이 클수록 해당 검증 조건에서 예측이 이 변수에 의존했다. "
        "비슷한 시차 변수끼리는 중요도를 나눌 수 있고, 값은 변수의 인과 효과를 뜻하지 않는다.", "",
        "![검증 구간 변수 중요도](figures/12_prediction_features.png)", "",
        "보조 지표인 시간당 입차량은 같은 테스트 시각에서 기본 예측만 비교했다. "
        f"직전 시간 입차량을 썼을 때 MAE는 {mean_absolute_error(groups['test']['actual_entries'], groups['test']['entries_lag_1h']):,.1f}대, "
        f"전날 같은 시각 입차량을 썼을 때는 {mean_absolute_error(groups['test']['actual_entries'], groups['test']['entries_lag_24h']):,.1f}대였다.", "",
        "## 6. 검증과 재현", "",
        "- 학습·검증·테스트를 목표 시각의 순서대로 분할했다. 테스트 점수는 모델과 설정을 고른 뒤 계산했다.",
        "- 방문객 환산치·사후 관람객 수는 전체 모델의 피처 목록에서 제외했다.",
        "- 테스트는 자료가 유효한 가을·초겨울의 1시간 예측 평가다. 다시간 연쇄 예측이나 다른 연도로의 일반화는 여기서 평가하지 않았다.",
        "- `python -m src.prediction`으로 [테스트 예측 CSV](../data/processed/parking_predictions_2025.csv), "
        "[모델 및 입력 규격](../models/prediction_metadata.json), 보고서, 그래프를 재생성할 수 있다.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_models(directory: Path, evaluation: Evaluation) -> None:
    val_scores = scores(evaluation.validation, PRIMARY_LABELS)
    chosen = min(val_scores, key=lambda key: val_scores[key].mae)
    for name, pipeline in evaluation.models.items():
        joblib.dump(pipeline, directory / f"{name}.joblib", compress=3)
    metadata = {
        "time_zone": TIME_ZONE, "horizon_hours": 1, "target": "parking_occupancy",
        "target_hour": "예측하려는 시간 구간의 시작 KST. 직전 구간 종료 후 이 구간 끝의 점유를 예측.",
        "origin_hour": "마지막으로 사용 가능한 주차 관측 구간의 시작 KST. target_hour보다 1시간 전.",
        "periods_start_inclusive_end_exclusive": PERIODS, "random_seed": SEED,
        "selected_by_validation_mae": chosen, "model_features_ordered": FEATURE_SETS["base"],
        "input_constraints": {"weekday_number": "월=0~일=6", "is_holiday": "0/1, 사전 고정 달력", "history_quality": "valid", "required_lags_hours": [1, 24]},
        "model_parameters": evaluation.parameters,
        "models": {name: f"{name}.joblib" for name in evaluation.models},
        "weekday_hour_training_means": [
            {"weekday_number": int(weekday), "hour": int(hour), "mean": float(value)}
            for (weekday, hour), value in evaluation.baseline_means.items()
        ],
        "weekday_hour_training_fallback_mean": evaluation.baseline_fallback,
        "runtime_versions": {"python": sys.version.split()[0], **{name: version(name) for name in ("scikit-learn", "xgboost", "numpy", "pandas", "joblib")}},
    }
    (directory / MODEL_METADATA.name).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run(root: Path = PROJECT_ROOT) -> None:
    from .prediction_figures import write_figures

    hourly = load_hourly(root / MERGED_CSV)
    groups, candidates = split_hours(build_features(hourly))
    print("공통 시간 표본 · " + ", ".join(f"{key} {len(group):,}" for key, group in groups.items()), flush=True)
    evaluation = evaluate(groups)
    targets = [PREDICTIONS_CSV, PREDICTION_REPORT, MODEL_METADATA, *(Path("models") / f"{key}.joblib" for key in MODEL_LABELS)]
    with TemporaryDirectory(prefix=".prediction-", dir=root.resolve()) as temp:
        staging = Path(temp)
        evaluation.test.to_csv(staging / PREDICTIONS_CSV.name, encoding="utf-8-sig", float_format="%.8f")
        write_models(staging, evaluation)
        write_report(staging / PREDICTION_REPORT.name, evaluation, groups, candidates)
        write_figures(staging, evaluation)
        targets.extend(FIGURES / path.name for path in sorted(staging.glob("*.png")))
        for target in targets:
            absolute = root / target
            absolute.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staging / target.name, absolute)
    for target in (PREDICTIONS_CSV, PREDICTION_REPORT, MODEL_METADATA):
        print(root / target)


if __name__ == "__main__":
    run()
