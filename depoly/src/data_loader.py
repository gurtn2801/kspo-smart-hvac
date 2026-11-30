"""원본 CSV 읽기와 차량 기록의 시간별 집계."""

import csv
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from .config import SOURCE_FILES, YEAR_END, YEAR_START

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class SourceAudit:
    path: Path
    columns: tuple[str, ...]
    rows: int = 0
    missing: Counter[str] = field(default_factory=Counter)
    duplicate_keys: int = 0
    first: datetime | None = None
    last: datetime | None = None

    def record(self, values: list[str]) -> None:
        if len(values) != len(self.columns):
            raise ValueError(f"{self.path.name}: {self.rows + 1}번째 데이터 행의 열 수가 다릅니다.")
        self.rows += 1
        if "" in values:
            self.missing.update(name for name, value in zip(self.columns, values) if value == "")

    def record_time(self, stamp: datetime) -> None:
        if self.first is None or stamp < self.first:
            self.first = stamp
        if self.last is None or stamp > self.last:
            self.last = stamp


@dataclass
class HourlySource:
    audit: SourceAudit
    rows: dict[datetime, dict[str, str]]


@dataclass
class VehicleSource:
    audit: SourceAudit
    entries: Counter[datetime] = field(default_factory=Counter)
    exits: Counter[datetime] = field(default_factory=Counter)
    entry_days: Counter[date] = field(default_factory=Counter)
    entry_gates: Counter[str] = field(default_factory=Counter)
    exit_gates: Counter[str] = field(default_factory=Counter)
    duration_by_day: dict[str, Counter[date]] = field(
        default_factory=lambda: {key: Counter() for key in ("negative", "zero", "over_24h")}
    )
    duration_min_seconds: int | None = None
    duration_max_seconds: int | None = None
    first_exit: datetime | None = None
    last_exit: datetime | None = None
    opening_balance: int = 0
    issued_time_mismatches: int = 0


def find_source(root: Path, code: str) -> Path:
    raw = root / "데이터"
    pattern, _ = SOURCE_FILES[code]
    matches = sorted(path for path in raw.glob(pattern) if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"데이터 {code}: {raw / pattern}에서 파일을 1개 기대했으나 {len(matches)}개를 찾았습니다.")
    return matches[0]


def find_sources(root: Path) -> dict[str, Path]:
    return {code: find_source(root, code) for code in SOURCE_FILES}


def load_hourly(path: Path) -> "pd.DataFrame":
    import pandas as pd

    hourly = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["datetime"])
    calendar = pd.date_range(YEAR_START, YEAR_END, freq="h", inclusive="left")
    if not pd.DatetimeIndex(hourly["datetime"]).equals(calendar):
        raise ValueError("Phase 1 CSV의 시간축이 2025년 KST 전체 시간과 다릅니다.")
    if not hourly["day_validity"].isin(("valid", "caution", "invalid")).all():
        raise ValueError("Phase 1 CSV에 알 수 없는 날짜 품질 상태가 있습니다.")
    hourly["date"] = hourly["datetime"].dt.normalize()
    hourly["month"] = hourly["datetime"].dt.month
    hourly["hour"] = hourly["datetime"].dt.hour
    hourly["weekday_number"] = hourly["datetime"].dt.day_of_week
    hourly["day_group"] = hourly["weekday_number"].ge(5).map({True: "주말", False: "평일"})
    if hourly.groupby("date")["day_validity"].nunique().ne(1).any():
        raise ValueError("하루 안에서 품질 상태가 다른 시간대가 있습니다.")
    return hourly


def checked_header(reader, path: Path, required: set[str]) -> tuple[str, ...]:
    columns = tuple(next(reader, ()))
    missing = sorted(required.difference(columns))
    if missing or len(columns) != len(set(columns)):
        raise ValueError(f"{path.name}: 머리글을 확인하세요. 누락 열 {missing}, 중복 열 {len(columns) - len(set(columns))}개.")
    return columns


def read_hourly_source(path: Path, code: str) -> HourlySource:
    time_column = {"A": "관측일시", "D": "일시"}[code]
    required = {
        "A": {"LOCAL_ID", "휴일명", "공연유무", "공연명(원문)", "공연관람객수(원문)",
              "주차대수(원문)", "방문객수(원문)", "기온", "풍향(원문)", "강수량", "습도"},
        "D": {"지점", "지점명", "기온(°C)", "강수량(mm)", "풍속(m/s)", "습도(%)", "일사(MJ/m2)"},
    }[code]
    rows = {}
    source_ids = set()
    with path.open(encoding=SOURCE_FILES[code][1], newline="") as handle:
        reader = csv.reader(handle)
        columns = checked_header(reader, path, required | {time_column})
        audit = SourceAudit(path, columns)
        for values in reader:
            audit.record(values)
            row = dict(zip(columns, values))
            stamp = datetime.fromisoformat(row[time_column])
            if not YEAR_START <= stamp < YEAR_END or stamp != stamp.replace(minute=0, second=0, microsecond=0):
                raise ValueError(f"{path.name}: 2025년 정시 관측 시각이 필요합니다 ({stamp}).")
            if code == "D" and row["지점"] != "108":
                raise ValueError(f"{path.name}: 서울 108 이외의 지점이 포함되어 있습니다 ({row['지점']}).")
            if stamp in rows or (code == "A" and row["LOCAL_ID"] in source_ids):
                audit.duplicate_keys += 1
            if code == "A":
                source_ids.add(row["LOCAL_ID"])
            audit.record_time(stamp)
            rows[stamp] = row
    if not rows or audit.duplicate_keys:
        raise ValueError(f"{path.name}: 빈 입력 또는 중복 키 {audit.duplicate_keys:,}건을 확인하세요.")
    return HourlySource(audit, rows)


def inspect_events(path: Path) -> SourceAudit:
    with path.open(encoding=SOURCE_FILES["C"][1], newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        next(reader, None)
        columns = checked_header(reader, path, {"순번", "공연·행사명(원문)", "등록일시(regDate)"})
        audit = SourceAudit(path, columns)
        ids = set()
        date_index = columns.index("등록일시(regDate)")
        id_index = columns.index("순번")
        for row in reader:
            audit.record(row)
            key = row[id_index]
            audit.duplicate_keys += key in ids
            ids.add(key)
            if row[date_index]:
                audit.record_time(datetime.fromisoformat(row[date_index]))
    return audit


def read_vehicles(path: Path) -> VehicleSource:
    required = {"local_id", "entry_time", "exit_time", "entry_gate", "exit_gate", "issued_date"}
    with path.open(encoding=SOURCE_FILES["B"][1], newline="") as handle:
        reader = csv.reader(handle)
        columns = checked_header(reader, path, required)
        audit = SourceAudit(path, columns)
        source = VehicleSource(audit)
        ids = set()
        id_at, entry_at, exit_at, in_gate_at, out_gate_at, issued_at = (
            columns.index(name) for name in ("local_id", "entry_time", "exit_time", "entry_gate", "exit_gate", "issued_date")
        )
        for row in reader:
            audit.record(row)
            local_id, entry_raw, exit_raw = row[id_at], row[entry_at], row[exit_at]
            if not local_id or not entry_raw or not exit_raw:
                raise ValueError(f"{path.name}: {audit.rows}번째 데이터 행의 식별자 또는 입출차 시각이 비어 있습니다.")
            audit.duplicate_keys += local_id in ids
            ids.add(local_id)
            entry = datetime.fromisoformat(entry_raw)
            exit = datetime.fromisoformat(exit_raw)
            audit.record_time(entry)
            if source.first_exit is None or exit < source.first_exit:
                source.first_exit = exit
            if source.last_exit is None or exit > source.last_exit:
                source.last_exit = exit
            source.issued_time_mismatches += entry_raw != row[issued_at]
            source.entry_gates[row[in_gate_at]] += 1
            source.exit_gates[row[out_gate_at]] += 1
            day = entry.date()
            source.entry_days[day] += 1
            if YEAR_START <= entry < YEAR_END:
                source.entries[entry.replace(minute=0, second=0, microsecond=0)] += 1
            if YEAR_START <= exit < YEAR_END:
                source.exits[exit.replace(minute=0, second=0, microsecond=0)] += 1
            source.opening_balance += (entry < YEAR_START) - (exit < YEAR_START)

            seconds = int((exit - entry).total_seconds())
            if source.duration_min_seconds is None or seconds < source.duration_min_seconds:
                source.duration_min_seconds = seconds
            if source.duration_max_seconds is None or seconds > source.duration_max_seconds:
                source.duration_max_seconds = seconds
            if seconds < 0:
                source.duration_by_day["negative"][day] += 1
            elif seconds == 0:
                source.duration_by_day["zero"][day] += 1
            elif seconds > 86_400:
                source.duration_by_day["over_24h"][day] += 1
    if not audit.rows or audit.duplicate_keys:
        raise ValueError(f"{path.name}: 빈 입력 또는 중복 LOCAL_ID {audit.duplicate_keys:,}건을 확인하세요.")
    return source
