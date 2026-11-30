"""`python -m src.data_quality`로 Phase 1 산출물을 재현한다."""

import csv
import os
from calendar import monthrange
from collections import Counter
from datetime import date
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config import (
    DATA_DICTIONARY, MERGED_CSV, PROJECT_ROOT, QUALITY_REPORT, SOURCE_FILES, TIME_ZONE,
    TRUNCATED_AFTER_DAY, TRUNCATED_MONTH_ROWS, TRUNCATED_SAMPLE_MONTHS, YEAR,
)
from .data_loader import SourceAudit, VehicleSource, find_sources, inspect_events, read_hourly_source, read_vehicles
from .preprocessing import DAY, merge_hourly, optional_float, validate_hourly

FIELD_DESCRIPTIONS = {
    "datetime": ("시각", "KST 정시. `[HH:00, HH+1:00)` 구간의 시작."),
    "weekday": ("문자", "KST 시각으로 계산한 요일. 월~일."),
    "parking_occupancy": ("정수 · 대", "B의 구간 끝 누적 입차 수에서 누적 출차 수를 뺀 값. `day_validity`와 함께 사용."),
    "entries": ("정수 · 대", "B에서 구간 안의 입차 기록 수. 0은 B에 해당 시간의 입차가 기록되지 않았음을 뜻함."),
    "exits": ("정수 · 대", "B에서 구간 안의 출차 기록 수. 0은 B에 해당 시간의 출차가 기록되지 않았음을 뜻함."),
    "in_dataset_A": ("정수 · 0/1", "A에 해당 시각 행이 있으면 1."),
    "parking_occupancy_a_raw": ("정수 · 대", "A의 `주차대수(원문)`. A 미기록 시 공란."),
    "occupancy_matches_A": ("정수 · 0/1", "A와 B 재계산 점유대수가 같으면 1, 다르면 0. A 미기록 시 공란."),
    "holiday_name_raw": ("문자", "A의 휴일명. `in_dataset_A`와 함께 공란을 해석."),
    "performance_record": ("정수 · 0/1", "A의 공연 표시가 있으면 1, A 행이 있으나 표시가 없으면 0. A 미기록 시 공란."),
    "performance_name_raw": ("문자", "A의 공연명 원문. 한 행에 여러 공연명이 들어갈 수 있음."),
    "performance_audience_raw": ("정수 · 명", "A의 공연관람객 수 원문. 반복·합산 표기이므로 시각별 관객 수 합계에 사용 시 중복될 수 있음."),
    "visitor_est_raw": ("정수 · 명", "A의 주차대수 배수로 계산된 방문객 수. 예측 입력이나 목표변수에서 제외."),
    "in_dataset_D": ("정수 · 0/1", "ASOS 서울 108에 해당 시각 행이 있으면 1."),
    "temperature": ("실수 · °C", "D의 기온을 숫자로 변환."),
    "humidity": ("실수 · %", "D의 상대습도를 숫자로 변환."),
    "wind_speed": ("실수 · m/s", "D의 풍속을 숫자로 변환."),
    "precipitation_raw": ("숫자 원문 · mm", "D의 강수량을 표시 형식과 공란까지 보존."),
    "precipitation_category": ("범주", "`no_asos_record`는 D 행 없음, `unrecorded`는 D 행의 강수량 공란, `zero_recorded`는 기록값 0, `positive`는 양수."),
    "solar_radiation_raw": ("숫자 원문 · MJ/m²", "D의 일사를 표시 형식과 공란까지 보존."),
    "temperature_a_raw": ("숫자 원문", "A의 기온. D와 대조용."),
    "humidity_a_raw": ("숫자 원문", "A의 습도. D와 대조용."),
    "wind_direction_a_raw": ("숫자 원문", "A의 `풍향(원문)` 표기값. D 풍속과 대조용."),
    "precipitation_a_raw": ("숫자 원문", "A의 강수량. D와 대조용."),
    "day_validity": ("범주", "`valid` 유효, `caution` 주의, `invalid` 무효. 주차 분석과 학습은 기본적으로 `valid` 사용."),
    "invalid_reason": ("문자", "주의·무효 사유 코드. 둘 이상이면 쉼표로 연결. 유효일은 공란."),
}

REASON_DESCRIPTIONS = {
    "month_end_no_entries": "1~10월 월말일의 입차 기록 0건",
    "monthly_sample_truncation": "8·9월 입차 기록 절단",
    "date_ordered_truncation": "11월 7일 또는 12월 7일부터 입차 기록 불완전",
    "year_start_incomplete_opening": "연초 이전 입차 데이터 미확보로 시작 점유가 과소일 수 있음",
    "after_invalid_day": "무효일 다음날로 이전 입차 기록의 영향이 남을 수 있음",
}

SOURCE_TYPES = {
    "A": "관측·수집·등록 시각은 날짜·시간, `LOCAL_ID`·시·인원·대수는 정수, 방문객 배율과 기상값은 실수, 그 외 분류·공연명·URL은 문자열.",
    "B": "입차·출차·발행 시각은 날짜·시간, 수집·등록은 날짜, ID·게이트·제목은 문자열.",
    "C": "순번·본문 글자수는 정수, `regDate`는 등록 날짜·시간, 공연 일정과 제목은 원문 문자열.",
    "D": "지점번호는 정수, 일시는 날짜·시간, 관측 변수는 실수, 지점명은 문자열.",
}


def date_ranges(dates) -> str:
    runs = []
    for _, group in groupby(enumerate(sorted(dates)), key=lambda pair: pair[1].toordinal() - pair[0]):
        days = [day for _, day in group]
        runs.append(str(days[0]) if len(days) == 1 else f"{days[0]}~{days[-1]}")
    return ", ".join(runs) or "해당 없음"


def source_table(root: Path, audits: dict[str, SourceAudit]) -> list[str]:
    lines = [
        "| 자료 | 행 × 열 | 기준 시각 범위 | 중복 키 | 인코딩 |",
        "|---|---:|---|---:|---|",
    ]
    for code, audit in audits.items():
        period = f"{audit.first:%Y-%m-%d %H:%M:%S} ~ {audit.last:%Y-%m-%d %H:%M:%S}" if audit.first else "공란"
        lines.append(f"| {code} | {audit.rows:,} × {len(audit.columns)} | {period} | {audit.duplicate_keys:,} | {SOURCE_FILES[code][1]} |")
    lines.extend(["", "A와 D는 관측 시각, B는 입차 시각, C는 등록일시 기준이다. C는 구조만 확인했다.", ""])
    for code, audit in audits.items():
        missing = ", ".join(f"{column} {count:,}건" for column, count in audit.missing.items()) or "없음"
        columns = ", ".join(f"`{column}`" for column in audit.columns)
        lines.extend([
            f"- **{code}** `{audit.path.relative_to(root).as_posix()}`",
            f"  - 열 목록 {columns}",
            f"  - 데이터 형식 {SOURCE_TYPES[code]}",
            f"  - 공란 {missing}",
        ])
    return lines


def traffic_quality(vehicles: VehicleSource, day_rows: list[dict]) -> list[str]:
    no_entries = [date(YEAR, month, monthrange(YEAR, month)[1]) for month in range(1, 11)]
    no_entries = [day for day in no_entries if not vehicles.entry_days[day]]
    monthly = Counter()
    for day, count in vehicles.entry_days.items():
        if day.year == YEAR:
            monthly[day.month] += count
    capped_months = [f"{month}월" for month in range(1, 13) if monthly[month] == TRUNCATED_MONTH_ROWS]
    lines = [
        "### 차량 기록에서 확인한 결함",
        "",
        f"1. **월말 입차 기록 없음**. 1~10월 월말 중 {len(no_entries)}일에 입차 기록이 0건이었다. {date_ranges(no_entries)}.",
        f"2. **동일한 월별 건수**. {', '.join(capped_months) or '해당 월 없음'}에 각각 {TRUNCATED_MONTH_ROWS:,}건이 기록됐다. 절단 위치는 확인했으며 생성 원인은 자료에 명시되어 있지 않다.",
        f"3. **8·9월 표본 절단**. {YEAR}-08-01~{YEAR}-09-30에 속하는 {sum(monthrange(YEAR, month)[1] for month in TRUNCATED_SAMPLE_MONTHS)}일을 무효 처리했다.",
    ]
    late = []
    for month, cutoff in TRUNCATED_AFTER_DAY.items():
        partial = date(YEAR, month, cutoff)
        later = [date(YEAR, month, i) for i in range(cutoff + 1, monthrange(YEAR, month)[1] + 1)]
        cutoff_counts = sum(vehicles.entry_days[day] for day in later)
        late.append(f"{partial} {vehicles.entry_days[partial]:,}건, 이후 {len(later)}일 합계 {cutoff_counts:,}건")
    lines.extend([
        f"4. **11·12월 후반 절단**. {' / '.join(late)}. 각 월의 7일부터 무효 처리했다.",
        f"5. **연초 시작 점유**. {YEAR}-01-01 00:00 직전 계산값은 {vehicles.opening_balance:,}대다. 이전 연도 차량이 원본에서 확인되지 않아 1월 1일을 주의일로 판정했다.",
        "6. **체류시간 이상**. 점유대수 재현 계산에는 원본 입출차를 사용했다. 체류시간 분포 분석에서는 아래 구분을 보존한다.",
        "",
        "| 체류시간 | 건수 | 해당 입차일 수 | 입차일 범위 |",
        "|---|---:|---:|---|",
    ])
    for key, label in (("negative", "음수"), ("zero", "0초"), ("over_24h", "24시간 초과")):
        affected = vehicles.duration_by_day[key]
        lines.append(f"| {label} | {affected.total():,} | {len(affected):,} | {date_ranges(affected)} |")
    lines.extend([
        "",
        f"최소 체류시간 {vehicles.duration_min_seconds:,}초, 최대 {vehicles.duration_max_seconds / 3600:,.2f}시간. "
        f"출차 시각 범위 {vehicles.first_exit:%Y-%m-%d %H:%M:%S}~{vehicles.last_exit:%Y-%m-%d %H:%M:%S}. "
        f"`issued_date`와 입차시각이 다른 행은 {vehicles.issued_time_mismatches:,}건이다.",
        "",
        "| 월 | 입차 기록 | 유효일 | 주의일 | 무효일 |",
        "|---|---:|---:|---:|---:|",
    ])
    validity_by_month = Counter((int(row["datetime"][5:7]), row["day_validity"]) for row in day_rows)
    for month in range(1, 13):
        counts = [str(validity_by_month[month, status]) for status in ("valid", "caution", "invalid")]
        lines.append(f"| {month:02d}월 | {monthly[month]:,} | {' | '.join(counts)} |")
    lines.extend(["", "### 일자별 판정", ""])
    for status in ("valid", "caution", "invalid"):
        days = [date.fromisoformat(row["datetime"][:10]) for row in day_rows if row["day_validity"] == status]
        lines.append(f"- **{status} {len(days)}일**. {date_ranges(days)}")
    lines.extend(["", "### 게이트 코드", ""])
    for label, counts in (("입구", vehicles.entry_gates), ("출구", vehicles.exit_gates)):
        gates = ", ".join(f"{name or '(공란)'} {count:,}건" for name, count in counts.most_common())
        lines.append(f"- **{label} {len(counts)}종**. {gates}")
    return lines


def weather_quality(merged: list[dict]) -> list[str]:
    weather_rows = [row for row in merged if row["in_dataset_D"]]
    lines = [
        "### ASOS 기상자료",
        "",
        f"서울 108 관측소의 시간별 자료 {len(weather_rows):,}행을 사용했다. 통합 시간축에는 서울 108 자료가 없는 시각 {len(merged) - len(weather_rows):,}개가 있다.",
        "",
        "| 변수 | 관측값 범위 | D 원본 공란 | 값 범위 검사 |",
        "|---|---|---:|---|",
    ]
    for key, label, lower, upper in (
        ("temperature", "기온 °C", None, None), ("humidity", "습도 %", 0, 100),
        ("wind_speed", "풍속 m/s", 0, None), ("precipitation_raw", "강수량 mm", 0, None),
        ("solar_radiation_raw", "일사 MJ/m²", 0, None),
    ):
        values = [float(row[key]) for row in weather_rows if row[key] not in (None, "")]
        observed_range = f"{min(values):g}~{max(values):g}" if values else "공란"
        out_of_range = sum((lower is not None and value < lower) or (upper is not None and value > upper) for value in values)
        check = f"범위 밖 {out_of_range:,}건" if lower is not None or upper is not None else "관측 범위 기록"
        lines.append(f"| {label} | {observed_range} | {len(weather_rows) - len(values):,} | {check} |")

    overlap = [row for row in weather_rows if row["in_dataset_A"]]
    lines.extend(["", f"A·D가 같은 시각에 있는 {len(overlap):,}행의 기상값을 대조했다. 양쪽 공란은 일치로 집계했다.", ""])
    for derived, raw, label in (
        ("temperature", "temperature_a_raw", "기온"), ("humidity", "humidity_a_raw", "습도"),
        ("wind_speed", "wind_direction_a_raw", "D 풍속 ↔ A `풍향(원문)`"),
        ("precipitation_raw", "precipitation_a_raw", "강수량"),
    ):
        matches = sum(optional_float(row[raw]) == optional_float(row[derived]) for row in overlap)
        lines.append(f"- {label} {matches:,}/{len(overlap):,} 일치")
    return lines


def quality_report(root: Path, audits: dict[str, SourceAudit], vehicles: VehicleSource, merged: list[dict]) -> str:
    matches = sum(row["occupancy_matches_A"] == 1 for row in merged)
    unchanged_without_a = sum(
        not current["in_dataset_A"] and current["parking_occupancy"] == previous["parking_occupancy"]
        for previous, current in zip(merged, merged[1:])
    )
    unchanged_with_a = sum(
        current["in_dataset_A"] and current["parking_occupancy"] == previous["parking_occupancy"]
        for previous, current in zip(merged, merged[1:])
    )
    day_rows = merged[::24]
    lines = [
        "# 2025 올림픽공원 통합 데이터 품질검토",
        "",
        "## 1. 작업 개요",
        "",
        f"{TIME_ZONE} 기준 2025년 전체 시간축에 시간별 연계데이터(A), 차량 입출차(B), 서울 ASOS(D)를 결합했다.",
        "",
        "## 2. 사용 데이터",
        "",
        *source_table(root, audits),
        "",
        "## 3. 구현 내용",
        "",
        "시간당 입차·출차는 해당 구간의 기록 수다. 주차 점유대수는 각 시간 구간 직전까지의 잔량에 그 시간 입차를 더하고 출차를 뺀 값이다. 기상과 공연 표시는 구간 시작 시각으로 결합했다.",
        "",
        "## 4. 분석 결과",
        "",
        f"- 통합 시간축 **{len(merged):,}행**. {merged[0]['datetime']}~{merged[-1]['datetime']}.",
        f"- A의 주차대수 검증 **{matches:,}/{audits['A'].rows:,}시간 일치**. 불일치 0시간.",
        f"- A 미기록 **{len(merged) - audits['A'].rows:,}시간** 중 직전 점유대수와 같은 시각 **{unchanged_without_a:,}시간**. "
        f"A에 기록된 시각 중에서도 **{unchanged_with_a:,}시간**은 직전 점유대수와 같았다.",
        f"- 2025년 시간축에 집계된 입차 **{sum(row['entries'] for row in merged):,}건**, 출차 **{sum(row['exits'] for row in merged):,}건**.",
        f"- A의 공연 표시 **{sum(row['performance_record'] == 1 for row in merged):,}시간**. C의 등록일시는 자료 구조 파악에 사용했다.",
        "",
        *weather_quality(merged),
        "",
        "## 5. 발견된 문제",
        "",
        *traffic_quality(vehicles, day_rows),
        "",
        "## 6. 생성된 파일",
        "",
        f"- 통합 데이터 `{MERGED_CSV.as_posix()}`",
        f"- 품질검토 `{QUALITY_REPORT.as_posix()}`",
        f"- 데이터 사전 `{DATA_DICTIONARY.as_posix()}`",
        "",
        "## 7. 다음 단계",
        "",
        "Phase 2는 `day_validity == 'valid'`를 기본 필터로 사용한다. 공연 표시가 있는 시간과 없는 시간을 비교할 때 A 자료가 없는 시각은 별도로 식별한다.",
    ]
    return "\n".join(lines) + "\n"


def data_dictionary() -> str:
    lines = [
        "# 2025 올림픽공원 통합 데이터 사전",
        "",
        f"파일 `{MERGED_CSV.as_posix()}` · UTF-8 BOM · 시간대 {TIME_ZONE}",
        "",
        "A는 올림픽공원 시간별 연계데이터, B는 차량 입출차 상세기록, D는 기상청 ASOS 서울 108이다. 원본 경로는 [품질검토](data_quality.md)에 있다.",
        "",
        "| 열 | 형식 · 단위 | 정의 |",
        "|---|---|---|",
        *(f"| `{field}` | {kind} | {meaning} |" for field, (kind, meaning) in FIELD_DESCRIPTIONS.items()),
        "",
        "## 날짜 판정 사유",
        "",
        *(f"- `{code}` · {description}" for code, description in REASON_DESCRIPTIONS.items()),
        "",
        "주차 점유대수는 B의 원본 입출차 이벤트를 누적한 값이다. 원천 구간이 무효인 날의 값도 검증에 쓰이므로 `day_validity`와 함께 해석한다. 관측되지 않은 A·D 원본값과 D의 강수량·일사 공란은 CSV 공란으로 기록한다. `in_dataset_A`와 `in_dataset_D`로 원본 행 존재 여부를 확인할 수 있다.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(root: Path, merged: list[dict], report: str) -> None:
    if tuple(merged[0]) != tuple(FIELD_DESCRIPTIONS):
        raise ValueError("통합 CSV의 열과 데이터 사전 정의가 다릅니다.")
    pending = []
    try:
        for relative, content in ((MERGED_CSV, None), (QUALITY_REPORT, report), (DATA_DICTIONARY, data_dictionary())):
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            encoding = "utf-8-sig" if content is None else "utf-8"
            with NamedTemporaryFile(mode="w", dir=target.parent, encoding=encoding, newline="", delete=False) as handle:
                pending.append((Path(handle.name), target))
                if content is None:
                    writer = csv.DictWriter(handle, fieldnames=FIELD_DESCRIPTIONS)
                    writer.writeheader()
                    writer.writerows(merged)
                else:
                    handle.write(content)
        for temporary, target in pending:
            os.replace(temporary, target)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def run(root: Path = PROJECT_ROOT) -> None:
    paths = find_sources(root)
    for code, path in paths.items():
        print(f"입력 {code} · {path.relative_to(root)}", flush=True)
    linked = read_hourly_source(paths["A"], "A")
    weather = read_hourly_source(paths["D"], "D")
    events = inspect_events(paths["C"])
    print("차량별 입출차 원본을 시간 단위로 집계합니다.", flush=True)
    vehicles = read_vehicles(paths["B"])
    merged = merge_hourly(linked, vehicles, weather)
    validate_hourly(merged, linked, vehicles, weather)
    audits = {"A": linked.audit, "B": vehicles.audit, "C": events, "D": weather.audit}
    write_outputs(root, merged, quality_report(root, audits, vehicles, merged))
    print(f"통합 {len(merged):,}행 · A 주차대수 {linked.audit.rows:,}시간 전부 일치")
    for relative in (MERGED_CSV, QUALITY_REPORT, DATA_DICTIONARY):
        print(root / relative)


if __name__ == "__main__":
    run()
