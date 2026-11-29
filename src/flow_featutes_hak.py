from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd


# Условная задержка для ретроспективного эксперимента.
# Заменить после проверки времени публикации источника.
FLOW_DELAY_HOURS = 48

# Более старые наблюдения считаем недоступными.
FLOW_MAX_AGE_HOURS = 168

FLOW_DIRECTIONS = {
    "kr_to_kh":  ("Красноярский край",   "Республика Хакасия"),
    "kh_to_kr":  ("Республика Хакасия",  "Красноярский край"),
    "kh_to_kem": ("Республика Хакасия",  "Кемеровская область"),
    "kh_to_tyv": ("Республика Хакасия",  "Республика Тыва"),
}

FLOW_FEATURE_COLUMNS = [
    f"flow_{name}_{suffix}"
    for name in FLOW_DIRECTIONS
    for suffix in (
        "last",
        "change_24h",
        "missing",
        "change_missing",
    )
]


def load_hak_flow_history(db_file):
    path = Path(db_file)

    if not path.is_file():
        raise FileNotFoundError(f"Нет базы перетоков: {path}")

    with sqlite3.connect(str(path)) as connection:
        data = pd.read_sql_query(
            """
            SELECT d, hour, src, dst, mw
            FROM flows
            WHERE src = ? OR dst = ?
            """,
            connection,
            params=("Республика Хакасия", "Республика Хакасия"),
        )

    hours = pd.to_numeric(data["hour"], errors="raise")

    if (
        hours.isna().any()
        or (hours != hours.round()).any()
        or not hours.between(0, 23).all()
    ):
        raise ValueError("Часы flows должны быть целыми от 0 до 23.")

    data["timestamp"] = (
        pd.to_datetime(data["d"], errors="raise").dt.normalize()
        + pd.to_timedelta(hours.astype(int), unit="h")
    )

    data["mw"] = pd.to_numeric(data["mw"], errors="coerce")

    if data.duplicated(["timestamp", "src", "dst"]).any():
        raise ValueError(
            "В flows есть дубли timestamp/src/dst. "
            "Нужно проверить версии данных, а не усреднять их."
        )

    return data.sort_values("timestamp").reset_index(drop=True)


def _last_available(series, query_times, max_age_hours):
    """Последнее наблюдение не позднее query_time, без bfill."""
    values = np.full(len(query_times), np.nan, dtype=float)

    if series.empty:
        return values

    positions = series.index.get_indexer(
        query_times,
        method="pad",
    )

    valid_rows = np.flatnonzero(positions >= 0)

    if len(valid_rows) == 0:
        return values

    source_positions = positions[valid_rows]
    observed_times = series.index.take(source_positions)

    ages = query_times.take(valid_rows) - observed_times

    fresh = ages <= pd.Timedelta(hours=max_age_hours)
    selected_rows = valid_rows[fresh]
    selected_positions = source_positions[fresh]

    values[selected_rows] = series.to_numpy(
        dtype=float
    )[selected_positions]

    return values


def add_hak_flow_features(
    feature_data,
    flow_data,
    issue_time=None,
    delay_hours=FLOW_DELAY_HOURS,
    max_age_hours=FLOW_MAX_AGE_HOURS,
):
    """
    feature_data['time'] — origin_time строки признаков.

    Для обучения:
        доступность относительно origin_time.

    Для ежедневного прогноза:
        дополнительно ограничена временем текущего выпуска.
    """
    result = feature_data.copy()

    if "time" not in result.columns:
        raise ValueError("В признаках отсутствует столбец time.")

    origins = pd.DatetimeIndex(
        pd.to_datetime(result["time"], errors="raise")
    )

    if origins.hasnans:
        raise ValueError("В time имеются NaT.")

    cutoff = origins - pd.Timedelta(hours=delay_hours)

    if issue_time is not None:
        issue_cutoff = (
            pd.Timestamp(issue_time)
            - pd.Timedelta(hours=delay_hours)
        )

        cutoff = pd.DatetimeIndex([
            min(timestamp, issue_cutoff)
            for timestamp in cutoff
        ])

    previous_cutoff = cutoff - pd.Timedelta(hours=24)

    for name, (src, dst) in FLOW_DIRECTIONS.items():
        part = flow_data.loc[
            (flow_data["src"] == src)
            & (flow_data["dst"] == dst),
            ["timestamp", "mw"],
        ].copy()

        part = part.loc[
            np.isfinite(part["mw"].to_numpy(dtype=float))
        ]

        series = (
            part.set_index("timestamp")["mw"]
            .sort_index()
        )

        current = _last_available(
            series,
            cutoff,
            max_age_hours,
        )

        previous = _last_available(
            series,
            previous_cutoff,
            max_age_hours,
        )

        difference = current - previous

        result[f"flow_{name}_last"] = np.nan_to_num(
            current,
            nan=0.0,
        )

        result[f"flow_{name}_change_24h"] = np.nan_to_num(
            difference,
            nan=0.0,
        )

        result[f"flow_{name}_missing"] = (
            ~np.isfinite(current)
        ).astype(int)

        result[f"flow_{name}_change_missing"] = (
            ~np.isfinite(difference)
        ).astype(int)

    return result