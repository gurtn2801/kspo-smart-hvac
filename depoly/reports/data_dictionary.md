# 2025 올림픽공원 통합 데이터 사전

파일 `data/processed/hourly_merged_2025.csv` · UTF-8 BOM · 시간대 Asia/Seoul

A는 올림픽공원 시간별 연계데이터, B는 차량 입출차 상세기록, D는 기상청 ASOS 서울 108이다. 원본 경로는 [품질검토](data_quality.md)에 있다.

| 열 | 형식 · 단위 | 정의 |
|---|---|---|
| `datetime` | 시각 | KST 정시. `[HH:00, HH+1:00)` 구간의 시작. |
| `weekday` | 문자 | KST 시각으로 계산한 요일. 월~일. |
| `parking_occupancy` | 정수 · 대 | B의 구간 끝 누적 입차 수에서 누적 출차 수를 뺀 값. `day_validity`와 함께 사용. |
| `entries` | 정수 · 대 | B에서 구간 안의 입차 기록 수. 0은 B에 해당 시간의 입차가 기록되지 않았음을 뜻함. |
| `exits` | 정수 · 대 | B에서 구간 안의 출차 기록 수. 0은 B에 해당 시간의 출차가 기록되지 않았음을 뜻함. |
| `in_dataset_A` | 정수 · 0/1 | A에 해당 시각 행이 있으면 1. |
| `parking_occupancy_a_raw` | 정수 · 대 | A의 `주차대수(원문)`. A 미기록 시 공란. |
| `occupancy_matches_A` | 정수 · 0/1 | A와 B 재계산 점유대수가 같으면 1, 다르면 0. A 미기록 시 공란. |
| `holiday_name_raw` | 문자 | A의 휴일명. `in_dataset_A`와 함께 공란을 해석. |
| `performance_record` | 정수 · 0/1 | A의 공연 표시가 있으면 1, A 행이 있으나 표시가 없으면 0. A 미기록 시 공란. |
| `performance_name_raw` | 문자 | A의 공연명 원문. 한 행에 여러 공연명이 들어갈 수 있음. |
| `performance_audience_raw` | 정수 · 명 | A의 공연관람객 수 원문. 반복·합산 표기이므로 시각별 관객 수 합계에 사용 시 중복될 수 있음. |
| `visitor_est_raw` | 정수 · 명 | A의 주차대수 배수로 계산된 방문객 수. 예측 입력이나 목표변수에서 제외. |
| `in_dataset_D` | 정수 · 0/1 | ASOS 서울 108에 해당 시각 행이 있으면 1. |
| `temperature` | 실수 · °C | D의 기온을 숫자로 변환. |
| `humidity` | 실수 · % | D의 상대습도를 숫자로 변환. |
| `wind_speed` | 실수 · m/s | D의 풍속을 숫자로 변환. |
| `precipitation_raw` | 숫자 원문 · mm | D의 강수량을 표시 형식과 공란까지 보존. |
| `precipitation_category` | 범주 | `no_asos_record`는 D 행 없음, `unrecorded`는 D 행의 강수량 공란, `zero_recorded`는 기록값 0, `positive`는 양수. |
| `solar_radiation_raw` | 숫자 원문 · MJ/m² | D의 일사를 표시 형식과 공란까지 보존. |
| `temperature_a_raw` | 숫자 원문 | A의 기온. D와 대조용. |
| `humidity_a_raw` | 숫자 원문 | A의 습도. D와 대조용. |
| `wind_direction_a_raw` | 숫자 원문 | A의 `풍향(원문)` 표기값. D 풍속과 대조용. |
| `precipitation_a_raw` | 숫자 원문 | A의 강수량. D와 대조용. |
| `day_validity` | 범주 | `valid` 유효, `caution` 주의, `invalid` 무효. 주차 분석과 학습은 기본적으로 `valid` 사용. |
| `invalid_reason` | 문자 | 주의·무효 사유 코드. 둘 이상이면 쉼표로 연결. 유효일은 공란. |

## 날짜 판정 사유

- `month_end_no_entries` · 1~10월 월말일의 입차 기록 0건
- `monthly_sample_truncation` · 8·9월 입차 기록 절단
- `date_ordered_truncation` · 11월 7일 또는 12월 7일부터 입차 기록 불완전
- `year_start_incomplete_opening` · 연초 이전 입차 데이터 미확보로 시작 점유가 과소일 수 있음
- `after_invalid_day` · 무효일 다음날로 이전 입차 기록의 영향이 남을 수 있음

주차 점유대수는 B의 원본 입출차 이벤트를 누적한 값이다. 원천 구간이 무효인 날의 값도 검증에 쓰이므로 `day_validity`와 함께 해석한다. 관측되지 않은 A·D 원본값과 D의 강수량·일사 공란은 CSV 공란으로 기록한다. `in_dataset_A`와 `in_dataset_D`로 원본 행 존재 여부를 확인할 수 있다.
