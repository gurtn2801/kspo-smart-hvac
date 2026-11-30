"""Phase 1 입력과 시간축 설정."""

from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YEAR = 2025
YEAR_START = datetime(YEAR, 1, 1)
YEAR_END = datetime(YEAR + 1, 1, 1)
TIME_ZONE = "Asia/Seoul"

SOURCE_FILES = {
    "A": ("02_*/*전체7803건_정제.csv", "utf-8-sig"),
    "B": ("03_*/*_2025_전체.csv", "utf-8-sig"),
    "C": ("01_*/*_전체_정제2502.csv", "utf-8-sig"),
    "D": ("04_*/*시간별기상*.csv", "cp949"),
}

MERGED_CSV = Path("data/processed/hourly_merged_2025.csv")
QUALITY_REPORT = Path("reports/data_quality.md")
DATA_DICTIONARY = Path("reports/data_dictionary.md")

# 현재 원본 스냅샷에서 확인한 절단 구간. 재수집 뒤에는 다시 검토한다.
TRUNCATED_SAMPLE_MONTHS = (8, 9)
TRUNCATED_AFTER_DAY = {11: 7, 12: 7}
TRUNCATED_MONTH_ROWS = 65_534
WEEKDAYS = "월화수목금토일"
