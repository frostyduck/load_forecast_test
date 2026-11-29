import sqlite3
import numpy as np
import pandas as pd


WEATHER_COLUMNS = [
    "temperature_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "snowfall",
    "pressure_msl",
    "surface_pressure",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "relative_humidity_2m",
    "cloud_cover",
    "hdd_18_hour",
    "cdd_18_hour",
]

def fit_load_calibration(
    train_data: pd.DataFrame,
) -> tuple[float, float]:
    """Оценка приведения СО ЕЭС к шкале АТС по обучающей выборке."""
    pairs = train_data[
        ["actual_consumption_raw", "actual_consumption"]
    ].apply(pd.to_numeric, errors="coerce")

    pairs = (
        pairs.replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    # Исключаем нулевые/отрицательные значения:
    # для региональной нагрузки они, вероятнее всего, ошибочны.
    pairs = pairs.loc[
        (pairs["actual_consumption_raw"] > 0)
        & (pairs["actual_consumption"] > 0)
    ]

    if len(pairs) < 720:
        raise ValueError(
            "Для калибровки требуется минимум 720 валидных пар."
        )

    x = pairs["actual_consumption_raw"].to_numpy(dtype=float)
    y = pairs["actual_consumption"].to_numpy(dtype=float)

    x_mean = x.mean()
    y_mean = y.mean()
    denominator = np.sum((x - x_mean) ** 2)

    if denominator <= 0:
        raise ValueError("Оперативная нагрузка не имеет вариации.")

    b = float(
        np.sum((x - x_mean) * (y - y_mean)) / denominator
    )
    a = float(y_mean - b * x_mean)

    if b <= 0:
        raise ValueError(
            f"Подозрительный коэффициент b={b:.4f}. "
            "Проверьте соответствие рядов и временных меток."
        )

    print(f"Приведение нагрузки: АТС ≈ {a:.3f} + {b:.6f} × СО")

    return a, b


def apply_load_calibration(
    data: pd.DataFrame,
    a: float,
    b: float,
) -> pd.DataFrame:
    """Создаёт отдельный ряд на шкале АТС, сохраняя исходный факт СО."""
    result = data.copy()

    raw = pd.to_numeric(
        result["actual_consumption_raw"], errors="coerce"
    )
    raw = raw.replace([np.inf, -np.inf], np.nan)
    raw = raw.where(raw > 0)

    result["load_on_ats_scale"] = a + b * raw

    return result


def load_irkutsk_data(db_path: str) -> pd.DataFrame:
    """
    Загружает почасовой датасет Иркутской области из irkutsk_load.sqlite.

    Временная основа БД: Europe/Moscow.
    Цель: actual_consumption, МВт·ч за час (численно эквивалентно средней МВт).
    """
    with sqlite3.connect(db_path) as conn:
        load_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                dt_utc,
                work_slot_id,
                d,
                hour,
                actual_consumption,
                actual_consumption_raw,
                planned_consumption,
                planned_generation,
                actual_generation,
                average_price,
                source
            FROM load_hourly
            WHERE actual_consumption IS NOT NULL
            ORDER BY dt_msk
            """,
            conn,
        )

        weather_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                work_slot_id,
                point_name,
                kind,
                temperature_2m,
                apparent_temperature,
                precipitation,
                rain,
                snowfall,
                pressure_msl,
                surface_pressure,
                wind_speed_10m,
                wind_direction_10m,
                wind_gusts_10m,
                relative_humidity_2m,
                cloud_cover,
                hdd_18_hour,
                cdd_18_hour
            FROM weather_hourly
            WHERE kind = 'archive'
            ORDER BY dt_msk
            """,
            conn,
        )

    load_df["timestamp"] = pd.to_datetime(load_df["dt_msk"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["dt_msk"])

    # Пока веса метеоточек отсутствуют — используем простое среднее.
    # В дальнейшем желательно заменить на веса по населению или электропотреблению.
    weather_agg = (
        weather_df
        .groupby("timestamp", as_index=False)[WEATHER_COLUMNS]
        .mean()
        .rename(columns={col: f"weather_{col}" for col in WEATHER_COLUMNS})
    )

    df = (
        load_df
        .merge(weather_agg, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Базовые календарные признаки
    df["hour_0_23"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Циклическое кодирование
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_0_23"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_0_23"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    return df

def load_krasnoyarsk_data(db_path: str) -> pd.DataFrame:
    """
    Загружает почасовой датасет Красноярского края из krasnoyarsk_load.sqlite.

    Временная основа БД: Europe/Moscow.
    Цель: actual_consumption, МВт·ч за час (численно эквивалентно средней МВт).
    """
    with sqlite3.connect(db_path) as conn:
        load_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                dt_utc,
                work_slot_id,
                d,
                hour,
                actual_consumption,
                actual_consumption_raw,
                planned_consumption,
                planned_generation,
                actual_generation,
                average_price,
                source
            FROM load_hourly
            WHERE actual_consumption IS NOT NULL
            ORDER BY dt_msk
            """,
            conn,
        )

        weather_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                work_slot_id,
                point_name,
                kind,
                temperature_2m,
                apparent_temperature,
                precipitation,
                rain,
                snowfall,
                pressure_msl,
                surface_pressure,
                wind_speed_10m,
                wind_direction_10m,
                wind_gusts_10m,
                relative_humidity_2m,
                cloud_cover,
                hdd_18_hour,
                cdd_18_hour
            FROM weather_hourly
            WHERE kind = 'archive'
            ORDER BY dt_msk
            """,
            conn,
        )

    load_df["timestamp"] = pd.to_datetime(load_df["dt_msk"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["dt_msk"])

    # Пока веса метеоточек отсутствуют — используем простое среднее.
    # В дальнейшем желательно заменить на веса по населению или электропотреблению.
    weather_agg = (
        weather_df
        .groupby("timestamp", as_index=False)[WEATHER_COLUMNS]
        .mean()
        .rename(columns={col: f"weather_{col}" for col in WEATHER_COLUMNS})
    )

    df = (
        load_df
        .merge(weather_agg, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Базовые календарные признаки
    df["hour_0_23"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Циклическое кодирование
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_0_23"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_0_23"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    return df

def load_khakasia_data(db_path: str) -> pd.DataFrame:
    """
    Загружает почасовой датасет Хакасии

    Временная основа БД: Europe/Moscow.
    Цель: actual_consumption, МВт·ч за час (численно эквивалентно средней МВт).
    """
    with sqlite3.connect(db_path) as conn:
        load_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                dt_utc,
                work_slot_id,
                d,
                hour,
                actual_consumption,
                actual_consumption_raw,
                planned_consumption,
                planned_generation,
                actual_generation,
                average_price,
                source
            FROM load_hourly
            WHERE actual_consumption IS NOT NULL
               OR actual_consumption_raw IS NOT NULL
            ORDER BY dt_msk
            """,
            conn,
        )

        weather_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                work_slot_id,
                point_name,
                kind,
                temperature_2m,
                apparent_temperature,
                precipitation,
                rain,
                snowfall,
                pressure_msl,
                surface_pressure,
                wind_speed_10m,
                wind_direction_10m,
                wind_gusts_10m,
                relative_humidity_2m,
                cloud_cover,
                hdd_18_hour,
                cdd_18_hour
            FROM weather_hourly
            WHERE kind = 'archive'
            ORDER BY dt_msk
            """,
            conn,
        )

    load_df["timestamp"] = pd.to_datetime(load_df["dt_msk"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["dt_msk"])

    # Пока веса метеоточек отсутствуют — используем простое среднее.
    # В дальнейшем желательно заменить на веса по населению или электропотреблению.
    weather_agg = (
        weather_df
        .groupby("timestamp", as_index=False)[WEATHER_COLUMNS]
        .mean()
        .rename(columns={col: f"weather_{col}" for col in WEATHER_COLUMNS})
    )

    df = (
        load_df
        .merge(weather_agg, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Базовые календарные признаки
    df["hour_0_23"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Циклическое кодирование
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_0_23"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_0_23"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    return df

def load_kemerovo_data(db_path: str) -> pd.DataFrame:
    """
    Загружает почасовой датасет Кемеровской области из kemerovo_load.sqlite.

    Временная основа БД: Europe/Moscow.
    Цель: actual_consumption, МВт·ч за час (численно эквивалентно средней МВт).
    """
    with sqlite3.connect(db_path) as conn:
        load_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                dt_utc,
                work_slot_id,
                d,
                hour,
                actual_consumption,
                actual_consumption_raw,
                planned_consumption,
                planned_generation,
                actual_generation,
                average_price,
                source
            FROM load_hourly
            WHERE actual_consumption IS NOT NULL
               OR actual_consumption_raw IS NOT NULL
            ORDER BY dt_msk
            """,
            conn,
        )

        weather_df = pd.read_sql_query(
            """
            SELECT
                dt_msk,
                work_slot_id,
                point_name,
                kind,
                temperature_2m,
                apparent_temperature,
                precipitation,
                rain,
                snowfall,
                pressure_msl,
                surface_pressure,
                wind_speed_10m,
                wind_direction_10m,
                wind_gusts_10m,
                relative_humidity_2m,
                cloud_cover,
                hdd_18_hour,
                cdd_18_hour
            FROM weather_hourly
            WHERE kind = 'archive'
            ORDER BY dt_msk
            """,
            conn,
        )

    load_df["timestamp"] = pd.to_datetime(load_df["dt_msk"])
    weather_df["timestamp"] = pd.to_datetime(weather_df["dt_msk"])

    # Пока веса метеоточек отсутствуют — используем простое среднее.
    # В дальнейшем желательно заменить на веса по населению или электропотреблению.
    weather_agg = (
        weather_df
        .groupby("timestamp", as_index=False)[WEATHER_COLUMNS]
        .mean()
        .rename(columns={col: f"weather_{col}" for col in WEATHER_COLUMNS})
    )

    df = (
        load_df
        .merge(weather_agg, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # Базовые календарные признаки
    df["hour_0_23"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["day_of_year"] = df["timestamp"].dt.dayofyear
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # Циклическое кодирование
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_0_23"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_0_23"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)

    return df


if __name__ == "__main__":
    df = load_irkutsk_data("irkutsk_load.sqlite")

    print(df.shape)
    print(df[[
        "timestamp",
        "actual_consumption",
        "planned_consumption",
        "weather_temperature_2m",
        "weather_apparent_temperature",
        "weather_hdd_18_hour",
    ]].head(10))

    print("\nДиапазон дат:")
    print(df["timestamp"].min(), "—", df["timestamp"].max())

    print("\nПропуски по столбцам:")
    print(df.isna().sum().sort_values(ascending=False).head(20))





