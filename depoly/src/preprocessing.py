"""2025년 KST 시간축과 데이터 품질 판정을 만들고 A·B·D를 결합한다."""

from calendar import monthrange
from datetime import date, datetime, timedelta

from .config import TRUNCATED_AFTER_DAY, TRUNCATED_SAMPLE_MONTHS, WEEKDAYS, YEAR, YEAR_END, YEAR_START
from .data_loader import HourlySource, VehicleSource

DAY = timedelta(days=1)
HOUR = timedelta(hours=1)


def classify_days(vehicles: VehicleSource) -> dict[date, tuple[str, tuple[str, ...]]]:
    flags = {}
    for offset in range((YEAR_END - YEAR_START).days):
        day = YEAR_START.date() + offset * DAY
        reasons = []
        month_end = monthrange(YEAR, day.month)[1]
        if day.month <= 10 and day.day == month_end and not vehicles.entry_days[day]:
            reasons.append("month_end_no_entries")
        if day.month in TRUNCATED_SAMPLE_MONTHS:
            reasons.append("monthly_sample_truncation")
        if day.month in TRUNCATED_AFTER_DAY and day.day >= TRUNCATED_AFTER_DAY[day.month]:
            reasons.append("date_ordered_truncation")

        if reasons:
            flags[day] = ("invalid", tuple(reasons))
        elif day == YEAR_START.date() and vehicles.opening_balance == 0:
            flags[day] = ("caution", ("year_start_incomplete_opening",))
        elif flags.get(day - DAY, ("", ()))[0] == "invalid":
            flags[day] = ("caution", ("after_invalid_day",))
        else:
            flags[day] = ("valid", ())
    return flags


def precipitation_category(precipitation: str | None) -> str:
    if precipitation is None:
        return "no_asos_record"
    if precipitation == "":
        return "unrecorded"
    return "zero_recorded" if float(precipitation) == 0 else "positive"


def optional_float(value: str | float | None) -> float | None:
    return None if value in (None, "") else float(value)


def merge_hourly(linked: HourlySource, vehicles: VehicleSource, weather: HourlySource) -> list[dict]:
    flags = classify_days(vehicles)
    occupancy = vehicles.opening_balance
    merged = []
    for index in range((YEAR_END - YEAR_START) // HOUR):
        stamp = YEAR_START + index * HOUR
        entries, exits = vehicles.entries[stamp], vehicles.exits[stamp]
        occupancy += entries - exits
        linked_row = linked.rows.get(stamp, {})
        weather_row = weather.rows.get(stamp, {})
        linked_occupancy = linked_row.get("주차대수(원문)")
        day_validity, reasons = flags[stamp.date()]
        precipitation = weather_row.get("강수량(mm)")
        performance = linked_row.get("공연유무")
        if performance not in (None, "공연", "없음"):
            raise ValueError(f"{stamp}: 알 수 없는 공연유무 값 {performance!r}")

        merged.append({
            "datetime": stamp.isoformat(sep=" "),
            "weekday": WEEKDAYS[stamp.weekday()],
            "parking_occupancy": occupancy,
            "entries": entries,
            "exits": exits,
            "in_dataset_A": int(bool(linked_row)),
            "parking_occupancy_a_raw": linked_occupancy,
            "occupancy_matches_A": int(occupancy == int(linked_occupancy)) if linked_occupancy else None,
            "holiday_name_raw": linked_row.get("휴일명"),
            "performance_record": int(performance == "공연") if performance is not None else None,
            "performance_name_raw": linked_row.get("공연명(원문)"),
            "performance_audience_raw": linked_row.get("공연관람객수(원문)"),
            "visitor_est_raw": linked_row.get("방문객수(원문)"),
            "in_dataset_D": int(bool(weather_row)),
            "temperature": optional_float(weather_row.get("기온(°C)")),
            "humidity": optional_float(weather_row.get("습도(%)")),
            "wind_speed": optional_float(weather_row.get("풍속(m/s)")),
            "precipitation_raw": precipitation,
            "precipitation_category": precipitation_category(precipitation),
            "solar_radiation_raw": weather_row.get("일사(MJ/m2)"),
            "temperature_a_raw": linked_row.get("기온"),
            "humidity_a_raw": linked_row.get("습도"),
            "wind_direction_a_raw": linked_row.get("풍향(원문)"),
            "precipitation_a_raw": linked_row.get("강수량"),
            "day_validity": day_validity,
            "invalid_reason": ",".join(reasons),
        })
    return merged


def validate_hourly(merged: list[dict], linked: HourlySource, vehicles: VehicleSource, weather: HourlySource) -> None:
    expected_hours = (YEAR_END - YEAR_START) // HOUR
    if len(merged) != expected_hours or any(
        datetime.fromisoformat(row["datetime"]) != YEAR_START + index * HOUR for index, row in enumerate(merged)
    ):
        raise ValueError("2025년 시간축의 길이·순서·간격이 기준과 다릅니다.")
    linked_rows = [row for row in merged if row["in_dataset_A"]]
    mismatches = [row["datetime"] for row in linked_rows if row["occupancy_matches_A"] != 1]
    if len(linked_rows) != linked.audit.rows or mismatches:
        raise ValueError(f"A·B 주차 점유 검증 실패. 불일치 {len(mismatches):,}시간, 예시 {mismatches[:5]}")
    if sum(row["in_dataset_D"] for row in merged) != weather.audit.rows:
        raise ValueError("D 기상자료의 시간별 결합 행 수가 원본과 다릅니다.")
    if sum(row["entries"] for row in merged) != vehicles.entries.total() or sum(
        row["exits"] for row in merged
    ) != vehicles.exits.total():
        raise ValueError("B의 2025년 입차·출차 합계와 통합 결과가 다릅니다.")
    for stamp, row in zip((YEAR_START + index * HOUR for index in range(expected_hours)), merged):
        original = weather.rows.get(stamp, {})
        if (row["precipitation_raw"], row["solar_radiation_raw"]) != (
            original.get("강수량(mm)"), original.get("일사(MJ/m2)")
        ):
            raise ValueError(f"{stamp}: D의 강수량 또는 일사 원본값이 변경되었습니다.")
