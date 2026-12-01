"""올림픽공원 스마트 공조 결과 통합 Streamlit 대시보드."""

from __future__ import annotations

import base64
from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import MERGED_CSV, PROJECT_ROOT
from src.inference import predict_target
from src.optimization import comfort_metrics, optimize_start_time
from src.scenarios import audience_profile, constant_weather, historical_weather, load_scenario
from src.thermal_model import ControlSchedule, ThermalParameters, simulate

PREDICTIONS_CSV = Path("data/processed/parking_predictions_2025.csv")
FIGURES = PROJECT_ROOT / "reports/figures"
HEADER_IMAGE = PROJECT_ROOT / "assets/kspo_dome.jpg"

NAVY = "#14283f"
ACCENT = "#f28c28"
CHART_COLORS = ["#1f4e79", "#f28c28", "#3a9d8f", "#8c6bb1", "#d1495b"]

# 화면 키 → (메뉴 이름, 화면 제목, 한 줄 설명)
PAGES = {
    "home": ("홈", "올림픽공원 스마트 공조", "공공데이터 기반 KSPO DOME 공조 예측 제어 시뮬레이터"),
    "simulation": ("2R2C 시뮬레이션", "2R2C 실내온도 시뮬레이션", "공연 조건과 공조 시작 시점에 따른 실내온도 변화"),
    "optimization": ("공조 최적화", "공조 시작 시각과 에너지 비교", "쾌적조건을 지키면서 전력량이 가장 작은 시작 시점 탐색"),
    "prediction": ("AI 주차 예측", "한 시간 뒤 주차 점유 예측", "저장된 Random Forest·XGBoost 모델 즉석 추론"),
}

SHORTCUTS = [
    ("simulation", "🌡️", "2R2C 시뮬레이션", "관객 수·외기·설비 조건을 바꿔 공연 전후 실내 공기와 열질량 온도를 계산합니다."),
    ("optimization", "⚡", "공조 최적화", "공조 시작 시각 후보를 비교해 쾌적범위를 지키는 최소 전력 운전을 추천합니다."),
    ("prediction", "🚗", "AI 주차 예측", "날짜와 시간을 고르면 1시간 뒤 주차 점유대수를 즉석에서 예측합니다."),
]


@st.cache_data
def header_image_base64() -> str:
    if not HEADER_IMAGE.exists():
        return ""
    return base64.b64encode(HEADER_IMAGE.read_bytes()).decode("ascii")


def inject_styles() -> None:
    st.markdown(f"""
    <style>
    [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
    [data-testid="collapsedControl"], header[data-testid="stHeader"] {{ display: none; }}
    .block-container {{ padding-top: 0; max-width: 1280px; }}
    .site-header {{
        position: relative; margin: 0 -1rem 1.6rem; border-radius: 0 0 18px 18px; overflow: hidden;
        background-size: cover; background-position: center 35%; color: #fff;
    }}
    .site-header .shade {{
        background: linear-gradient(180deg, rgba(10,22,38,.88) 0%, rgba(10,22,38,.55) 55%, rgba(10,22,38,.80) 100%);
        padding: 0 2.2rem;
    }}
    .site-nav {{
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: .6rem;
        padding: 1.1rem 0; border-bottom: 1px solid rgba(255,255,255,.28);
    }}
    .site-brand {{ font-size: 1.45rem; font-weight: 800; letter-spacing: .06em; color: #fff !important; text-decoration: none !important; }}
    .site-brand span {{ color: {ACCENT}; }}
    .site-menu {{ display: flex; flex-wrap: wrap; gap: .2rem; }}
    .site-menu a {{
        color: rgba(255,255,255,.86) !important; text-decoration: none !important; font-weight: 600;
        padding: .45rem .95rem; border-radius: 999px; font-size: .98rem;
    }}
    .site-menu a:hover {{ background: rgba(255,255,255,.14); color: #fff !important; }}
    .site-menu a.active {{ background: {ACCENT}; color: #fff !important; }}
    .site-hero {{ padding: 2.4rem 0 2.6rem; }}
    .site-hero.compact {{ padding: 1.3rem 0 1.5rem; }}
    .site-hero h1 {{ word-break: keep-all; color: #fff; font-size: 2.3rem; font-weight: 800; margin: 0 0 .35rem; padding: 0; }}
    .site-hero.compact h1 {{ font-size: 1.7rem; }}
    .site-hero p {{ color: rgba(255,255,255,.85); font-size: 1.05rem; margin: 0; }}
    .site-hero .eyebrow {{ color: {ACCENT}; font-weight: 700; font-size: .85rem; letter-spacing: .12em; margin-bottom: .4rem; }}
    .shortcut-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; margin: 0 0 2.2rem; }}
    .shortcut {{
        display: block; text-decoration: none !important; color: {NAVY} !important; background: #fff;
        border: 1px solid #e3e8ef; border-radius: 16px; padding: 1.3rem 1.4rem 1.1rem;
        box-shadow: 0 2px 10px rgba(20,40,63,.06); transition: transform .15s, box-shadow .15s, border-color .15s;
    }}
    .shortcut:hover {{ transform: translateY(-3px); box-shadow: 0 10px 24px rgba(20,40,63,.12); border-color: {ACCENT}; }}
    .shortcut .icon {{ font-size: 1.8rem; }}
    .shortcut h3 {{ color: {NAVY}; font-size: 1.2rem; font-weight: 800; margin: .5rem 0 .35rem; padding: 0; }}
    .shortcut p {{ color: #55606e; font-size: .92rem; line-height: 1.5; margin: 0 0 .8rem; }}
    .shortcut .go {{ color: {ACCENT}; font-weight: 700; font-size: .92rem; }}
    .section-title {{
        color: {NAVY}; font-size: 1.45rem; font-weight: 800; margin: 2.2rem 0 1rem;
        padding-left: .75rem; border-left: 5px solid {ACCENT};
    }}
    .flow-card {{ background: #f4f7fb; border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%; }}
    .flow-card .step {{ color: {ACCENT}; font-weight: 800; font-size: .82rem; letter-spacing: .08em; }}
    .flow-card h4 {{ color: {NAVY}; margin: .3rem 0 .3rem; padding: 0; font-size: 1.08rem; }}
    .flow-card p {{ color: #55606e; margin: 0; font-size: .92rem; }}
    [data-testid="stMetric"] {{ background: #f4f7fb; border-radius: 12px; padding: .8rem 1rem; }}
    [data-testid="stMetricValue"] {{ font-size: 1.55rem; font-weight: 700; color: {NAVY}; }}
    [data-testid="stMetricValue"] > div {{ white-space: normal; overflow: visible; }}
    .site-footer {{ color: #8a94a3; font-size: .82rem; text-align: center; margin: 3rem 0 1rem; }}
    </style>
    """, unsafe_allow_html=True)


def render_header(active: str) -> None:
    menu = "".join(
        f'<a href="?page={key}" target="_self" class="{"active" if key == active else ""}">{label}</a>'
        for key, (label, _, _) in PAGES.items()
    )
    _, title, subtitle = PAGES[active]
    image = header_image_base64()
    background = f"background-image: url('data:image/jpeg;base64,{image}');" if image else f"background: {NAVY};"
    hero_class = "site-hero" if active == "home" else "site-hero compact"
    eyebrow = '<div class="eyebrow">OLYMPIC PARK · PUBLIC DATA × AI</div>' if active == "home" else ""
    st.markdown(f"""
    <div class="site-header" style="{background}">
      <div class="shade">
        <nav class="site-nav">
          <a class="site-brand" href="?page=home" target="_self">KSPO <span>DOME</span></a>
          <div class="site-menu">{menu}</div>
        </nav>
        <div class="{hero_class}">{eyebrow}<h1>{title}</h1><p>{subtitle}</p></div>
      </div>
    </div>
    """, unsafe_allow_html=True)


def section_title(text: str) -> None:
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def styled(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        colorway=CHART_COLORS, template="plotly_white", font=dict(size=13),
        margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", y=1.08, x=0),
    )
    return figure


@st.cache_data
def load_hourly() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / MERGED_CSV, encoding="utf-8-sig", parse_dates=["datetime"])


@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / PREDICTIONS_CSV, encoding="utf-8-sig", parse_dates=["target_hour", "origin_hour"])


def metric_table(predictions: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "persistence": "직전 시간",
        "previous_day": "전날 같은 시간",
        "weekday_hour_mean": "요일×시간 평균",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
    }
    actual = predictions["actual_occupancy"]
    rows = []
    for column, label in labels.items():
        predicted = predictions[column]
        rows.append({
            "모델": label,
            "MAE 대": mean_absolute_error(actual, predicted),
            "RMSE 대": np.sqrt(mean_squared_error(actual, predicted)),
            "R²": r2_score(actual, predicted),
        })
    return pd.DataFrame(rows).set_index("모델")


def home_page() -> None:
    cards = "".join(
        f'<a class="shortcut" href="?page={key}" target="_self"><div class="icon">{icon}</div>'
        f'<h3>{title}</h3><p>{text}</p><span class="go">바로가기 →</span></a>'
        for key, icon, title, text in SHORTCUTS
    )
    st.markdown(f'<div class="shortcut-grid">{cards}</div>', unsafe_allow_html=True)
    overview_section()
    eda_section()


def overview_section() -> None:
    section_title("프로젝트 개요")
    st.write("올림픽공원 공공데이터로 방문 수요를 분석하고 KSPO DOME의 공조 시작 시각을 비교하는 가정 기반 시뮬레이터입니다.")
    steps = [
        ("STEP 1", "공공데이터", "주차 입출차 · 공연 표시 · 서울 ASOS"),
        ("STEP 2", "분석과 모델", "1시간 뒤 주차 점유 · 2R2C 열모델"),
        ("STEP 3", "의사결정", "공조 시작 시각 · 쾌적성 · 예상 전력"),
    ]
    for column, (step, title, text) in zip(st.columns(3), steps):
        column.markdown(f'<div class="flow-card"><div class="step">{step}</div><h4>{title}</h4><p>{text}</p></div>',
                        unsafe_allow_html=True)
    st.write("")
    one, two, three, four = st.columns(4)
    one.metric("통합 시간", "8,760시간")
    two.metric("분석 유효일", "237일")
    three.metric("공통 테스트", "864시간")
    four.metric("Random Forest MAE", "71.6대")
    st.markdown("""
    - 주차 예측은 공원 전체 방문 수요의 시간적 맥락을 제공합니다.
    - 공연장 관객 수는 주차대수에서 환산하지 않고 사용자가 별도로 설정합니다.
    """)
    st.warning("2R2C 결과와 에너지 값은 실측 설비자료로 보정되지 않은 시뮬레이션 기반 예상값입니다.")


def eda_section() -> None:
    section_title("데이터 품질과 탐색적 분석")
    hourly = load_hourly()
    counts = hourly.groupby("day_validity")["datetime"].count()
    one, two, three = st.columns(3)
    one.metric("전체 시간", f"{len(hourly):,}")
    two.metric("유효 시간", f"{counts.get('valid', 0):,}")
    three.metric("ASOS 결합 시간", f"{int(hourly['in_dataset_D'].sum()):,}")
    figures = {
        "데이터 품질": "01_data_quality.png",
        "시간별 자료 범위": "02_hourly_coverage.png",
        "주차 이용 패턴": "03_parking_patterns.png",
        "월별 주차": "04_monthly_parking.png",
        "공연 기록 비교": "05_performance_records.png",
        "기상과 주차": "06_weather_parking.png",
        "기상 상관관계": "07_weather_correlations.png",
        "차량 흐름": "08_vehicle_flow.png",
        "게이트 이용": "09_vehicle_gates.png",
    }
    selected = st.pills("분석 그림", list(figures), default="데이터 품질") or "데이터 품질"
    st.image(str(FIGURES / figures[selected]), width="stretch")
    st.caption("유효일 237일의 결과입니다. 8·9월 전체와 11·12월 7일 이후의 불완전한 차량 기록은 분석에서 제외했습니다.")


def prediction_page() -> None:
    predictions = load_predictions()
    st.info("날짜와 시간을 선택하면 저장된 Random Forest와 XGBoost 모델을 즉석에서 실행합니다. 실제 목표값은 모델 입력에서 제외하고 예측이 끝난 뒤 검증용으로만 표시합니다.")
    dates = predictions["target_hour"].dt.date.unique()
    left, right = st.columns(2)
    selected_date = left.selectbox("즉석 예측 날짜", dates, index=0)
    target_options = predictions.loc[predictions["target_hour"].dt.date == selected_date, "target_hour"].tolist()
    selected_target = right.selectbox("예측할 시간 구간", target_options, format_func=lambda value: f"{value:%H:%M} 구간 → {value + pd.Timedelta(hours=1):%H:%M} 점유")
    inference = predict_target(selected_target)

    first, second, third, fourth = st.columns(4)
    first.metric("Random Forest 예측", f"{inference.random_forest:,.0f}대")
    second.metric("XGBoost 예측", f"{inference.xgboost:,.0f}대")
    third.metric("실제 점유", f"{inference.actual_occupancy:,.0f}대")
    fourth.metric("Random Forest 절대오차", f"{abs(inference.random_forest - inference.actual_occupancy):,.1f}대")
    st.caption(
        f"{inference.origin_hour:%Y-%m-%d %H:%M} 구간이 끝난 직후, "
        f"{inference.target_hour:%H:%M}~{inference.target_hour + pd.Timedelta(hours=1):%H:%M} 구간 끝의 점유를 예측했습니다."
    )

    input_labels = {
        "hour": "목표 구간 시작 시",
        "weekday_number": "요일 번호 월0 일6",
        "month": "월",
        "is_weekend": "주말 여부",
        "is_holiday": "공휴일 여부",
        "occupancy_lag_1h": "1시간 전 점유",
        "occupancy_lag_2h": "2시간 전 점유",
        "occupancy_lag_3h": "3시간 전 점유",
        "occupancy_lag_24h": "24시간 전 점유",
        "occupancy_lag_168h": "168시간 전 점유",
    }
    input_table = pd.DataFrame({
        "입력 변수": [input_labels[name] for name in inference.inputs.index],
        "모델 입력값": ["결측 · 학습 중앙값으로 보정" if pd.isna(value) else f"{value:,.1f}" for value in inference.inputs],
    })
    with st.expander("모델이 실제로 사용한 입력값"):
        st.dataframe(input_table, hide_index=True, width="stretch")

    section_title("선택한 날짜의 예측과 실제")
    day = predictions[predictions["target_hour"].dt.date == selected_date]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=day.target_hour, y=day.actual_occupancy, name="실제", line=dict(width=3)))
    figure.add_trace(go.Scatter(x=day.target_hour, y=day.random_forest, name="Random Forest"))
    figure.add_trace(go.Scatter(x=day.target_hour, y=day.xgboost, name="XGBoost"))
    figure.update_layout(yaxis_title="주차 점유대수", xaxis_title="목표 시간 KST", hovermode="x unified")
    st.plotly_chart(styled(figure), width="stretch")

    section_title("독립 테스트 구간 전체 성능")
    st.dataframe(metric_table(predictions).style.format({"MAE 대": "{:.1f}", "RMSE 대": "{:.1f}", "R²": "{:.3f}"}), width="stretch")
    st.caption("2025년 독립 테스트 구간의 과거 재현 결과입니다. 현재·미래의 운영 예측에는 최신 주차 관측값을 연결해야 합니다.")


def scenario_inputs(config: dict) -> dict:
    """조건 입력 패널. 호출한 컨테이너(왼쪽 설정 열) 안에 그려진다."""
    with st.expander("공연 시나리오", expanded=True):
        selected_date = st.date_input("날짜", date(2025, 7, 27), min_value=date(2025, 1, 1), max_value=date(2025, 12, 31))
        show_time = st.time_input("공연 시작", time(19, 0), step=1800)
        duration = st.slider("공연 시간 분", 60, 240, 120, 30)
        people = st.slider("관객 수 가정", 0, 15000, int(config["occupancy"]["people"]), 500)
        mode = st.radio("계절 운전", ["냉방", "난방"], horizontal=True)
        weather_source = st.radio("외기 조건", ["2025 ASOS", "고정값"], horizontal=True)
        fixed_outdoor = st.number_input("고정 외기온도 °C", -15.0, 40.0, 30.0, 0.5, disabled=weather_source != "고정값")
        fixed_solar = st.number_input("고정 일사 W/m²", 0.0, 1000.0, 0.0, 25.0, disabled=weather_source != "고정값")
    comfort = config["comfort"]
    with st.expander("쾌적 조건", expanded=True):
        default_range = (
            (float(comfort["cooling_min_c"]), float(comfort["cooling_max_c"]))
            if mode == "냉방" else
            (float(comfort["heating_min_c"]), float(comfort["heating_max_c"]))
        )
        default_setpoint = float(comfort["cooling_setpoint_c"] if mode == "냉방" else comfort["heating_setpoint_c"])
        comfort_range = st.slider("공연 중 쾌적온도 범위 °C", 15.0, 30.0, default_range, 0.5)
        setpoint = st.slider("공조 설정온도 °C", 15.0, 30.0, default_setpoint, 0.5)
    with st.expander("건물과 설비 가정", expanded=False):
        resistance_scale = st.slider("열저항 R 배율", 0.5, 1.5, 1.0, 0.1)
        capacity_scale = st.slider("열용량 C 배율", 0.5, 1.5, 1.0, 0.1)
        cooling = st.number_input("최대 냉방 열출력 kW", 100.0, 15000.0, float(config["hvac"]["max_cooling_kw"]), 100.0)
        heating = st.number_input("최대 난방 열출력 kW", 100.0, 15000.0, float(config["hvac"]["max_heating_kw"]), 100.0)
        cop = st.number_input("COP", 1.0, 8.0, float(config["hvac"]["cooling_cop"] if mode == "냉방" else config["hvac"]["heating_cop"]), 0.1)
        initial_default = 29.0 if mode == "냉방" else 16.0
        initial = st.number_input("초기 실내·열질량 온도 °C", 5.0, 38.0, initial_default, 0.5)
    return dict(date=selected_date, show_time=show_time, duration=duration, people=people,
                mode="cooling" if mode == "냉방" else "heating", weather_source=weather_source,
                fixed_outdoor=fixed_outdoor, fixed_solar=fixed_solar, cooling=cooling,
                heating=heating, cop=cop, initial=initial, resistance_scale=resistance_scale,
                capacity_scale=capacity_scale, comfort_min=comfort_range[0],
                comfort_max=comfort_range[1], setpoint=setpoint)


def build_case(config: dict, inputs: dict) -> dict:
    step = int(config["simulation"]["step_minutes"])
    warmup = int(config["simulation"]["warmup_hours"] * 60)
    show_start = warmup
    show_end = show_start + inputs["duration"]
    finish = show_end + int(config["simulation"]["finish_minutes_after_show"])
    minutes = np.arange(0, finish + step, step, dtype=float)
    start_clock = pd.Timestamp.combine(inputs["date"], inputs["show_time"]) - pd.Timedelta(minutes=warmup)
    if inputs["weather_source"] == "2025 ASOS":
        weather = historical_weather(start_clock, len(minutes), step)
        outdoor, solar, assumed = weather.temperature_c, weather.solar_w_per_m2, weather.assumed_solar_hours
    else:
        outdoor, solar = constant_weather(len(minutes), inputs["fixed_outdoor"], inputs["fixed_solar"])
        assumed = 0
    people = audience_profile(minutes, show_start, show_end, inputs["people"],
                              int(config["occupancy"]["entry_start_minutes_before_show"]),
                              int(config["occupancy"]["exit_duration_minutes"]))
    configured = {section: dict(values) for section, values in config.items()}
    for name in ("outdoor_air_resistance_k_per_w", "mass_air_resistance_k_per_w"):
        configured["building"][name] *= inputs["resistance_scale"]
    for name in ("air_capacity_j_per_k", "mass_capacity_j_per_k"):
        configured["building"][name] *= inputs["capacity_scale"]
    configured["occupancy"]["people"] = inputs["people"]
    configured["hvac"]["max_cooling_kw"] = inputs["cooling"]
    configured["hvac"]["max_heating_kw"] = inputs["heating"]
    configured["hvac"]["cooling_cop"] = inputs["cop"]
    configured["hvac"]["heating_cop"] = inputs["cop"]
    parameters = ThermalParameters.from_config(configured)
    return dict(minutes=minutes, start_clock=start_clock, show_start=show_start, show_end=show_end,
                outdoor=outdoor, solar=solar, people=people, parameters=parameters, setpoint=inputs["setpoint"],
                lower=inputs["comfort_min"], upper=inputs["comfort_max"], assumed=assumed, step=step)


def temperature_chart(frame: pd.DataFrame, case: dict) -> go.Figure:
    clock = case["start_clock"] + pd.to_timedelta(frame.minute, unit="m")
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=clock, y=frame.air_temperature_c, name="실내 공기", line=dict(width=3)))
    figure.add_trace(go.Scatter(x=clock, y=frame.mass_temperature_c, name="열질량"))
    figure.add_trace(go.Scatter(x=clock, y=frame.outdoor_temperature_c, name="외기", line=dict(dash="dot")))
    event_start = case["start_clock"] + pd.Timedelta(minutes=case["show_start"])
    event_end = case["start_clock"] + pd.Timedelta(minutes=case["show_end"])
    figure.add_hrect(y0=case["lower"], y1=case["upper"], fillcolor="green", opacity=0.1, line_width=0)
    figure.add_vrect(x0=event_start, x1=event_end, fillcolor="royalblue", opacity=0.08, line_width=0)
    figure.update_layout(yaxis_title="온도 °C", xaxis_title="시각 KST", hovermode="x unified")
    return figure


def settings_columns() -> tuple:
    settings, results = st.columns([1, 2.6], gap="large")
    with settings:
        st.markdown("**⚙️ 조건 설정**")
    return settings, results


def thermal_page() -> None:
    config = load_scenario()
    settings, results = settings_columns()
    with settings:
        lead = st.slider("공조 시작 시점 · 공연 전 분", 0, 180, 90, 30)
        inputs = scenario_inputs(config)
    case = build_case(config, inputs)
    control = ControlSchedule(case["show_start"] - lead, case["show_end"], case["setpoint"], inputs["mode"])
    result = simulate(case["parameters"], case["minutes"], case["outdoor"], case["solar"], case["people"],
                      control, inputs["initial"], inputs["initial"])
    violation, maximum = comfort_metrics(result.frame, case["show_start"], case["show_end"],
                                         case["lower"], case["upper"], case["step"])
    with results:
        one, two, three, four = st.columns(4)
        one.metric("예상 전력량", f"{result.electric_energy_kwh:,.0f} kWh")
        two.metric("공급 열량", f"{result.thermal_energy_kwh:,.0f} kWh thermal")
        three.metric("쾌적범위 이탈", f"{violation:,.0f}분")
        four.metric("최대 이탈", f"{maximum:.2f} °C")
        section_title("실내 공기·열질량 온도")
        st.plotly_chart(styled(temperature_chart(result.frame, case)), width="stretch")
        section_title("열부하 구성")
        loads = go.Figure()
        clock = case["start_clock"] + pd.to_timedelta(result.frame.minute, unit="m")
        loads.add_trace(go.Scatter(x=clock, y=result.frame.people_heat_kw, name="관객 현열"))
        loads.add_trace(go.Scatter(x=clock, y=result.frame.solar_heat_kw, name="일사 취득"))
        loads.add_trace(go.Scatter(x=clock, y=result.frame.hvac_thermal_kw, name="HVAC 열출력"))
        loads.update_layout(yaxis_title="열량 kW", xaxis_title="시각 KST", hovermode="x unified")
        st.plotly_chart(styled(loads), width="stretch")
        if case["assumed"]:
            st.warning(f"선택 범위의 ASOS 일사 공란 {case['assumed']}개 시간은 0 W/m²로 가정했습니다.")
        st.caption(f"초록 띠는 쾌적온도 범위, 파란 띠는 공연 시간입니다. 열수지 누적 잔차 {result.balance_residual_kwh:.6f} kWh · 모든 결과는 가정 기반 시뮬레이션 값입니다.")


def optimization_page() -> None:
    config = load_scenario()
    settings, results = settings_columns()
    with settings:
        inputs = scenario_inputs(config)
    case = build_case(config, inputs)
    candidates = list(config["simulation"]["start_candidates_minutes_before_show"])
    result = optimize_start_time(case["parameters"], case["minutes"], case["outdoor"], case["solar"],
                                 case["people"], case["show_start"], case["show_end"], candidates,
                                 case["setpoint"], case["lower"], case["upper"], inputs["mode"],
                                 inputs["initial"], inputs["initial"], case["step"])
    table = result.comparison.sort_values("start_minutes_before_show")
    display = table.rename(columns={
        "start_minutes_before_show": "공연 전 시작 분", "electric_energy_kwh": "전력량 kWh",
        "thermal_energy_kwh": "열량 kWh thermal", "violation_minutes": "이탈 분",
        "maximum_violation_c": "최대 이탈 °C", "feasible": "쾌적조건 충족",
    })
    with results:
        if result.recommended:
            lead = result.recommended.start_minutes_before_show
            st.success(f"추천 시작 시점은 공연 {lead}분 전입니다. 쾌적조건을 만족한 후보 중 예상 전력량이 가장 작습니다.")
            first, second, third = st.columns(3)
            first.metric("추천 전력량", f"{result.recommended.simulation.electric_energy_kwh:,.0f} kWh")
            second.metric("기준 운전 전력량", f"{result.baseline.simulation.electric_energy_kwh:,.0f} kWh")
            if result.baseline.feasible:
                saving = (result.baseline.simulation.electric_energy_kwh - result.recommended.simulation.electric_energy_kwh) / result.baseline.simulation.electric_energy_kwh * 100
                third.metric("시뮬레이션 기반 절감률", f"{saving:+.1f}%")
            else:
                third.metric("기준 운전", "쾌적조건 미충족")
        else:
            st.error("현재 설비 용량과 조건에서는 쾌적범위를 만족하는 시작 시각이 없습니다.")
        section_title("시작 시점별 예상 전력량")
        chart = go.Figure()
        chart.add_trace(go.Bar(x=table.start_minutes_before_show, y=table.electric_energy_kwh, name="예상 전력량"))
        chart.update_layout(xaxis_title="공연 전 공조 시작 분", yaxis_title="전력량 kWh", xaxis=dict(autorange="reversed"))
        st.plotly_chart(styled(chart), width="stretch")
        section_title("기준 운전과 추천 운전의 실내온도")
        selected = result.recommended or min(result.candidates, key=lambda item: (item.violation_minutes, item.simulation.electric_energy_kwh))
        comparison = go.Figure()
        for label, item in (("기준 운전", result.baseline), ("추천 또는 최소 이탈", selected)):
            clock = case["start_clock"] + pd.to_timedelta(item.simulation.frame.minute, unit="m")
            comparison.add_trace(go.Scatter(x=clock, y=item.simulation.frame.air_temperature_c, name=label))
        comparison.add_hrect(y0=case["lower"], y1=case["upper"], fillcolor="green", opacity=0.1, line_width=0)
        comparison.update_layout(yaxis_title="실내온도 °C", xaxis_title="시각 KST", hovermode="x unified")
        st.plotly_chart(styled(comparison), width="stretch")
        with st.expander("후보별 상세 비교표"):
            st.dataframe(display.style.format({"전력량 kWh": "{:,.1f}", "열량 kWh thermal": "{:,.1f}", "최대 이탈 °C": "{:.2f}"}), width="stretch")
        st.caption("같은 외기·관객·설비·쾌적 조건을 적용했습니다. 고정 COP 가정에서는 조기 운전이 에너지를 더 사용할 수 있습니다.")


def current_page() -> str:
    page = st.query_params.get("page", "home")
    return page if page in PAGES else "home"


def main() -> None:
    st.set_page_config(page_title="올림픽공원 스마트 공조", page_icon="🏟️", layout="wide",
                       initial_sidebar_state="collapsed")
    inject_styles()
    page = current_page()
    render_header(page)
    {
        "home": home_page,
        "simulation": thermal_page,
        "optimization": optimization_page,
        "prediction": prediction_page,
    }[page]()
    st.markdown('<div class="site-footer">NEOY와 친구들 · 2026년도 공공데이터 활용 경진대회 · '
                '모든 에너지 값은 가정 기반 시뮬레이션 결과입니다.</div>', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
