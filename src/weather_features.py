import numpy as np
import pandas as pd

# если Иркутск

# если Красноярск



def load_weather_features_irk(file_path: str) -> pd.DataFrame:
    """
    Расчёт внешних признаков на полной календарной почасовой шкале.

    timestamp должен быть в той же временной зоне и соглашении
    часов, что и timestamp нагрузки.
    """
    TEMP_COLUMNS = [
        "weather_temp_irkutsk",
        "weather_temp_bratsk",
        "weather_temp_ust_ilimsk",
        "weather_temp_angarsk",
    ]

    RADIATION_COLUMN = "weather_shortwave_radiation_irkutsk"

    weather = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    required = ["timestamp", *TEMP_COLUMNS, RADIATION_COLUMN]
    missing = [column for column in required if column not in weather]

    if missing:
        raise ValueError(
            f"В погодном файле отсутствуют столбцы: {missing}"
        )

    weather = weather[required].copy()

    if weather["timestamp"].isna().any():
        raise ValueError("В погодном файле имеются некорректные timestamp.")

    if weather["timestamp"].duplicated().any():
        raise ValueError("В погодном файле имеются дубли timestamp.")

    weather = (
        weather.sort_values("timestamp")
        .set_index("timestamp")
        .asfreq("h")
    )

    numeric_columns = TEMP_COLUMNS + [RADIATION_COLUMN]

    weather[numeric_columns] = (
        weather[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    if weather[numeric_columns].isna().any().any():
        raise ValueError(
            "Погодный архив имеет пропуски. "
            "Заполните или восстановите их до расчёта признаков."
        )

    # skipna=False: среднее должно использовать все четыре города.
    regional_temp = weather[TEMP_COLUMNS].mean(
        axis=1,
        skipna=False,
    )

    weather["weather_temp_region_mean"] = regional_temp

    weather["weather_temp_region_spread"] = (
        weather[TEMP_COLUMNS].max(axis=1)
        - weather[TEMP_COLUMNS].min(axis=1)
    )

    weather["weather_temp_region_mean_24h"] = (
        regional_temp.rolling(24, min_periods=24).mean()
    )

    weather["weather_temp_region_mean_72h"] = (
        regional_temp.rolling(72, min_periods=72).mean()
    )

    weather["weather_temp_region_change_24h"] = (
        regional_temp - regional_temp.shift(24)
    )

    # Начальные пороги; затем проверяются на временной валидации.
    cooling_degree = (regional_temp - 22.0).clip(lower=0.0)
    heating_degree = (18.0 - regional_temp).clip(lower=0.0)

    weather["weather_cooling_degree_hours_24h"] = (
        cooling_degree.rolling(24, min_periods=24).sum()
    )

    weather["weather_heating_degree_hours_24h"] = (
        heating_degree.rolling(24, min_periods=24).sum()
    )

    # При почасовом среднем в Вт/м² результат — Вт·ч/м².
    weather["weather_solar_energy_24h"] = (
        weather[RADIATION_COLUMN]
        .rolling(24, min_periods=24)
        .sum()
    )

    return weather.reset_index()

def load_weather_features_kr(file_path: str) -> pd.DataFrame:
    """
    Загрузка и расчёт погодных признаков на полной почасовой шкале.

    timestamp должен соответствовать временной зоне и соглашению
    часов нагрузки.

    Новые исходные переменные должны присутствовать в CSV.
    Производные признаки рассчитываются здесь, а не в загрузчике API.
    """
    TEMP_COLUMNS = [
        "weather_temp_krasnoyarsk",
        "weather_temp_achinsk",
        "weather_temp_kansk",
        "weather_temp_lesosibirsk",
        "weather_temp_minusinsk",
        "weather_temp_norilsk",
    ]

    RADIATION_COLUMNS = [
        "weather_shortwave_radiation_krasnoyarsk",
        "weather_shortwave_radiation_achinsk",
        "weather_shortwave_radiation_kansk",
    ]

    ATMOSPHERIC_COLUMNS = [
        "weather_humidity_krasnoyarsk",
        "weather_wind_speed_krasnoyarsk",
        "weather_cloud_cover_krasnoyarsk",
    ]

    numeric_columns = (
        TEMP_COLUMNS
        + RADIATION_COLUMNS
        + ATMOSPHERIC_COLUMNS
    )

    weather = pd.read_csv(
        file_path,
        parse_dates=["timestamp"],
    )

    required = ["timestamp", *numeric_columns]
    missing = [
        column
        for column in required
        if column not in weather.columns
    ]

    if missing:
        raise ValueError(
            f"В погодном файле отсутствуют столбцы: {missing}. "
            "Обновите CSV с помощью загрузчика погодных данных."
        )

    # Производные признаки пересчитываем здесь:
    # готовые столбцы из CSV не используем.
    weather = weather[required].copy()

    if weather["timestamp"].isna().any():
        raise ValueError(
            "В погодном файле имеются некорректные timestamp."
        )

    if weather["timestamp"].duplicated().any():
        raise ValueError(
            "В погодном файле имеются дубли timestamp."
        )

    weather = (
        weather.sort_values("timestamp")
        .set_index("timestamp")
        .asfreq("h")
    )

    weather[numeric_columns] = (
        weather[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    missing_counts = weather[numeric_columns].isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Погодный архив имеет пропуски. "
            "Восстановите их до расчёта признаков:\n"
            f"{missing_counts[missing_counts > 0].to_string()}"
        )

    # -----------------------------------------------------
    # 1. Существующие региональные температурные признаки.
    # Состав городов сохранён для сопоставимости результатов.
    # -----------------------------------------------------
    regional_temp = weather[TEMP_COLUMNS].mean(
        axis=1,
        skipna=False,
    )

    weather["weather_temp_region_mean"] = regional_temp

    weather["weather_temp_region_spread"] = (
        weather[TEMP_COLUMNS].max(axis=1)
        - weather[TEMP_COLUMNS].min(axis=1)
    )

    weather["weather_temp_region_mean_24h"] = (
        regional_temp.rolling(24, min_periods=24).mean()
    )

    weather["weather_temp_region_mean_72h"] = (
        regional_temp.rolling(72, min_periods=72).mean()
    )

    weather["weather_temp_region_change_24h"] = (
        regional_temp - regional_temp.shift(24)
    )

    # Стартовые пороги: проверяются на временной валидации.
    cooling_degree = (regional_temp - 22.0).clip(lower=0.0)
    heating_degree = (18.0 - regional_temp).clip(lower=0.0)

    weather["weather_cooling_degree_hours_24h"] = (
        cooling_degree.rolling(24, min_periods=24).sum()
    )

    weather["weather_heating_degree_hours_24h"] = (
        heating_degree.rolling(24, min_periods=24).sum()
    )

    # -----------------------------------------------------
    # 2. Солнечная радиация.
    # Старое название для Красноярска сохраняем.
    # -----------------------------------------------------
    weather["weather_solar_energy_24h"] = (
        weather["weather_shortwave_radiation_krasnoyarsk"]
        .rolling(24, min_periods=24)
        .sum()
    )

    for city in ["achinsk", "kansk"]:
        weather[f"weather_solar_energy_24h_{city}"] = (
            weather[f"weather_shortwave_radiation_{city}"]
            .rolling(24, min_periods=24)
            .sum()
        )

    # -----------------------------------------------------
    # 3. Локальная температурная инерция.
    # EWM использует только текущую и предыдущую погоду.
    # span — параметр сглаживания, а не строгое окно.
    # -----------------------------------------------------
    for city in ["krasnoyarsk", "achinsk", "kansk", "minusinsk"]:
        temperature = weather[f"weather_temp_{city}"]

        for span in [24, 72]:
            weather[f"weather_temp_ewm{span}_{city}"] = (
                temperature.ewm(
                    span=span,
                    adjust=False,
                    min_periods=span,
                ).mean()
            )

    # -----------------------------------------------------
    # 4. Нелинейные зависимости и взаимодействия.
    # Ветер в исходном CSV должен быть в м/с.
    # -----------------------------------------------------
    temperature = weather["weather_temp_krasnoyarsk"]
    humidity = weather["weather_humidity_krasnoyarsk"]
    wind = weather["weather_wind_speed_krasnoyarsk"]

    local_heating = (18.0 - temperature).clip(lower=0.0)
    local_cooling = (temperature - 22.0).clip(lower=0.0)

    weather["weather_heating_degree_krasnoyarsk"] = local_heating
    weather["weather_cooling_degree_krasnoyarsk"] = local_cooling

    # Эвристические признаки для ML,
    # не физические формулы расчёта теплопотребления.
    weather["weather_cold_wind_krasnoyarsk"] = (
        local_heating * wind
    )

    weather["weather_hot_humidity_krasnoyarsk"] = (
        local_cooling * humidity / 100.0
    )

    # Первые 71 часа содержат NaN в 72-часовых признаках.
    # Не заполняем их будущими значениями.
    return weather.reset_index()


def load_weather_features_kem(file_path: str) -> pd.DataFrame:
    """
    Загрузка и расчёт погодных признаков Кузбасса
    на полной почасовой шкале.

    timestamp должен соответствовать временной шкале нагрузки.
    Скорость ветра в CSV должна быть в м/с.
    """
    cities = [
        "kemerovo",
        "novokuznetsk",
        "prokopyevsk",
        "leninsk_kuznetsky",
        "mezhdurechensk",
        "tashtagol",
    ]

    radiation_cities = [
        "kemerovo",
        "novokuznetsk",
        "leninsk_kuznetsky",
    ]

    temp_columns = [
        f"weather_temp_{city}"
        for city in cities
    ]

    radiation_columns = [
        f"weather_shortwave_radiation_{city}"
        for city in radiation_cities
    ]

    atmospheric_columns = [
        "weather_humidity_kemerovo",
        "weather_wind_speed_kemerovo",
        "weather_cloud_cover_kemerovo",
    ]

    numeric_columns = (
        temp_columns
        + radiation_columns
        + atmospheric_columns
    )

    weather = pd.read_csv(file_path)

    required = ["timestamp", *numeric_columns]

    missing = [
        column
        for column in required
        if column not in weather.columns
    ]

    if missing:
        raise ValueError(
            f"В погодном файле отсутствуют столбцы: {missing}. "
            "Обновите CSV с помощью загрузчика погодных данных."
        )

    # Берём только исходную погоду.
    # Производные признаки пересчитываем ниже.
    weather = weather[required].copy()

    weather["timestamp"] = pd.to_datetime(
        weather["timestamp"],
        errors="raise",
    )

    if weather["timestamp"].isna().any():
        raise ValueError(
            "В погодном файле имеются пустые timestamp."
        )

    if weather["timestamp"].duplicated().any():
        raise ValueError(
            "В погодном файле имеются дубли timestamp."
        )

    weather = (
        weather.sort_values("timestamp")
        .set_index("timestamp")
        .asfreq("h")
    )

    weather[numeric_columns] = (
        weather[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    missing_counts = weather[numeric_columns].isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Погодный архив имеет пропуски. "
            "Восстановите их до расчёта признаков:\n"
            f"{missing_counts[missing_counts > 0].to_string()}"
        )

    # 1. Региональные температурные признаки.
    regional_temp = weather[temp_columns].mean(
        axis=1,
        skipna=False,
    )

    weather["weather_temp_region_mean"] = regional_temp

    weather["weather_temp_region_spread"] = (
        weather[temp_columns].max(axis=1)
        - weather[temp_columns].min(axis=1)
    )

    for window in [24, 72]:
        weather[f"weather_temp_region_mean_{window}h"] = (
            regional_temp
            .rolling(window, min_periods=window)
            .mean()
        )

    weather["weather_temp_region_change_24h"] = (
        regional_temp - regional_temp.shift(24)
    )

    cooling_degree = (regional_temp - 22.0).clip(lower=0.0)
    heating_degree = (18.0 - regional_temp).clip(lower=0.0)

    weather["weather_cooling_degree_hours_24h"] = (
        cooling_degree
        .rolling(24, min_periods=24)
        .sum()
    )

    weather["weather_heating_degree_hours_24h"] = (
        heating_degree
        .rolling(24, min_periods=24)
        .sum()
    )

    # 2. Солнечная радиация.
    # Сохраняем прежнее название признака для Кемерова.
    weather["weather_solar_energy_24h"] = (
        weather["weather_shortwave_radiation_kemerovo"]
        .rolling(24, min_periods=24)
        .sum()
    )

    for city in ["novokuznetsk", "leninsk_kuznetsky"]:
        weather[f"weather_solar_energy_24h_{city}"] = (
            weather[f"weather_shortwave_radiation_{city}"]
            .rolling(24, min_periods=24)
            .sum()
        )

    # 3. Локальная температурная инерция всех шести городов.
    for city in cities:
        temperature = weather[f"weather_temp_{city}"]

        for span in [24, 72]:
            weather[f"weather_temp_ewm{span}_{city}"] = (
                temperature.ewm(
                    span=span,
                    adjust=False,
                    min_periods=span,
                ).mean()
            )

    # 4. Нелинейные зависимости и взаимодействия.
    temperature = weather["weather_temp_kemerovo"]
    humidity = weather["weather_humidity_kemerovo"]
    wind = weather["weather_wind_speed_kemerovo"]

    local_heating = (18.0 - temperature).clip(lower=0.0)
    local_cooling = (temperature - 22.0).clip(lower=0.0)

    weather["weather_heating_degree_kemerovo"] = (
        local_heating
    )

    weather["weather_cooling_degree_kemerovo"] = (
        local_cooling
    )

    weather["weather_cold_wind_kemerovo"] = (
        local_heating * wind
    )

    weather["weather_hot_humidity_kemerovo"] = (
        local_cooling * humidity / 100.0
    )

    # Начальные NaN оконных признаков сохраняем:
    # первые 71 час нужны для прогрева, а не для прогнозирования.
    return weather.reset_index()

def load_weather_features_hak(file_path: str) -> pd.DataFrame:
    """
    Загрузка и расчёт погодных признаков Кузбасса
    на полной почасовой шкале.

    timestamp должен соответствовать временной шкале нагрузки.
    Скорость ветра в CSV должна быть в м/с.
    """
    cities = ["abakan", "chernogorsk", "sayanogorsk",
                         "sorsk", "abaza",
                         "shira"]

    radiation_cities = [
        "abakan", "chernogorsk", "sayanogorsk",
    ]

    temp_columns = [
        f"weather_temp_{city}"
        for city in cities
    ]

    radiation_columns = [
        f"weather_shortwave_radiation_{city}"
        for city in radiation_cities
    ]

    atmospheric_columns = [
        "weather_humidity_abakan",
        "weather_wind_speed_abakan",
        "weather_cloud_cover_abakan",
    ]

    numeric_columns = (
        temp_columns
        + radiation_columns
        + atmospheric_columns
    )

    weather = pd.read_csv(file_path)

    required = ["timestamp", *numeric_columns]

    missing = [
        column
        for column in required
        if column not in weather.columns
    ]

    if missing:
        raise ValueError(
            f"В погодном файле отсутствуют столбцы: {missing}. "
            "Обновите CSV с помощью загрузчика погодных данных."
        )

    # Берём только исходную погоду.
    # Производные признаки пересчитываем ниже.
    weather = weather[required].copy()

    weather["timestamp"] = pd.to_datetime(
        weather["timestamp"],
        errors="raise",
    )

    if weather["timestamp"].isna().any():
        raise ValueError(
            "В погодном файле имеются пустые timestamp."
        )

    if weather["timestamp"].duplicated().any():
        raise ValueError(
            "В погодном файле имеются дубли timestamp."
        )

    weather = (
        weather.sort_values("timestamp")
        .set_index("timestamp")
        .asfreq("h")
    )

    weather[numeric_columns] = (
        weather[numeric_columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    missing_counts = weather[numeric_columns].isna().sum()

    if missing_counts.any():
        raise ValueError(
            "Погодный архив имеет пропуски. "
            "Восстановите их до расчёта признаков:\n"
            f"{missing_counts[missing_counts > 0].to_string()}"
        )

    # 1. Региональные температурные признаки.
    regional_temp = weather[temp_columns].mean(
        axis=1,
        skipna=False,
    )

    weather["weather_temp_region_mean"] = regional_temp

    weather["weather_temp_region_spread"] = (
        weather[temp_columns].max(axis=1)
        - weather[temp_columns].min(axis=1)
    )

    for window in [24, 72]:
        weather[f"weather_temp_region_mean_{window}h"] = (
            regional_temp
            .rolling(window, min_periods=window)
            .mean()
        )

    weather["weather_temp_region_change_24h"] = (
        regional_temp - regional_temp.shift(24)
    )

    cooling_degree = (regional_temp - 22.0).clip(lower=0.0)
    heating_degree = (18.0 - regional_temp).clip(lower=0.0)

    weather["weather_cooling_degree_hours_24h"] = (
        cooling_degree
        .rolling(24, min_periods=24)
        .sum()
    )

    weather["weather_heating_degree_hours_24h"] = (
        heating_degree
        .rolling(24, min_periods=24)
        .sum()
    )

    # 2. Солнечная радиация.
    # Сохраняем прежнее название признака для Кемерова.
    weather["weather_solar_energy_24h"] = (
        weather["weather_shortwave_radiation_abakan"]
        .rolling(24, min_periods=24)
        .sum()
    )

    for city in ["chernogorsk", "sayanogorsk"]:
        weather[f"weather_solar_energy_24h_{city}"] = (
            weather[f"weather_shortwave_radiation_{city}"]
            .rolling(24, min_periods=24)
            .sum()
        )

    # 3. Локальная температурная инерция всех шести городов.
    for city in cities:
        temperature = weather[f"weather_temp_{city}"]

        for span in [24, 72]:
            weather[f"weather_temp_ewm{span}_{city}"] = (
                temperature.ewm(
                    span=span,
                    adjust=False,
                    min_periods=span,
                ).mean()
            )

    # 4. Нелинейные зависимости и взаимодействия.
    temperature = weather["weather_temp_abakan"]
    humidity = weather["weather_humidity_abakan"]
    wind = weather["weather_wind_speed_abakan"]

    local_heating = (18.0 - temperature).clip(lower=0.0)
    local_cooling = (temperature - 22.0).clip(lower=0.0)

    weather["weather_heating_degree_abakan"] = (
        local_heating
    )

    weather["weather_cooling_degree_abakan"] = (
        local_cooling
    )

    weather["weather_cold_wind_abakan"] = (
        local_heating * wind
    )

    weather["weather_hot_humidity_abakan"] = (
        local_cooling * humidity / 100.0
    )

    # Начальные NaN оконных признаков сохраняем:
    # первые 71 час нужны для прогрева, а не для прогнозирования.
    return weather.reset_index()



def merge_weather_features(
    data: pd.DataFrame,
    weather: pd.DataFrame,
) -> pd.DataFrame:
    """Присоединяет новые погодные признаки без дублирования столбцов."""
    feature_columns = [
        column
        for column in weather.columns
        if column != "timestamp"
    ]

    overlapping = [
        column
        for column in feature_columns
        if column in data.columns
    ]

    return (
        data.drop(columns=overlapping)
        .merge(
            weather,
            on="timestamp",
            how="left",
            validate="one_to_one",
        )
    )