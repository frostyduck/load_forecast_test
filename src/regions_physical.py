# src/regions_physical.py
"""Регион-специфичные настройки для Physical NHITS-BiTCN.
Выбор региона — одна строка REGION в шапке train_physical.py / forecast_physical.py."""
from pathlib import Path

REGION = "khakasia"    # "irkutsk" | "krasnoyarsk" | "kuzbass" | "khakasia"

if REGION == "irkutsk":
    from src.data_loader_rusal import load_irkutsk_data
    from src.weather_features import load_weather_features_irk
    REGION_CFG = dict(
        key           = "irkutsk",
        db_file       = Path("data/irkutsk_load.sqlite"),
        weather_file  = Path("data/multicity_weather_features_irk.csv"),
        flow_db_file  = Path("data/overflow_flows.sqlite"),
        flow_region   = "Иркутская область",
        artifact_dir  = Path("outputs/nhits_irk_physical_final"),
        output_dir    = Path("outputs/nhits_irk_physical_eval"),
        cities        = ["irkutsk", "bratsk", "angarsk", "usolye_sibirskoye", "ust_ilimsk"],
        rad_col       = "weather_shortwave_radiation_irkutsk",
        unique_id     = "irk",
        load_data     = load_irkutsk_data,
        load_weather  = load_weather_features_irk,
        loss_kind="hybrid",  # "hybrid" | "asymmetric"
        best_variant="A_temp",  # переопределяет FINAL_VARIANT в train_pipeline
        blend_mode="median",  # "median" | "weighted"
        w_nhits=None,  # число, только если blend_mode="weighted"
    )

elif REGION == "krasnoyarsk":
    from src.data_loader_rusal import load_krasnoyarsk_data
    from src.weather_features import load_weather_features_kr
    REGION_CFG = dict(
        key           = "krasnoyarsk",
        db_file       = Path("data/krasnoyarsk_load.sqlite"),
        weather_file  = Path("data/multicity_weather_features_kr.csv"),
        flow_db_file  = Path("data/overflow_flows.sqlite"),
        flow_region   = "Красноярский край",
        artifact_dir  = Path("outputs/nhits_kras_physical_final"),
        output_dir    = Path("outputs/nhits_kras_physical_eval"),
        cities        = ["krasnoyarsk", "achinsk", "kansk", "lesosibirsk", "minusinsk"],
        rad_col       = "weather_shortwave_radiation_krasnoyarsk",
        unique_id     = "kras",
        load_data     = load_krasnoyarsk_data ,
        load_weather  = load_weather_features_kr,
        loss_kind="asymmetric",  # "hybrid" | "asymmetric"
        best_variant="L_G+anchors",  # переопределяет FINAL_VARIANT в train_pipeline
        blend_mode="weighted",
        w_nhits=0.9,
    )

elif REGION == "kuzbass":
    from src.data_loader_rusal import load_kemerovo_data
    from src.weather_features import load_weather_features_kem
    REGION_CFG = dict(
        key           = "kuzbass",
        db_file       = Path("data/kemerovo_load.sqlite"),
        weather_file  = Path("data/multicity_weather_features_kemerovo.csv"),
        flow_db_file  = Path("data/overflow_flows.sqlite"),
        flow_region   = "Кемеровская область",
        artifact_dir  = Path("outputs/nhits_kem_physical_final"),
        output_dir    = Path("outputs/nhits_kem_physical_eval"),
        cities        = ["kemerovo", "novokuznetsk", "belovo",
                         "mezhdurechensk", "prokopyevsk",
                         "leninsk_kuznetsky", "yurga"],
        rad_col       = "weather_shortwave_radiation_kemerovo",
        unique_id     = "kem",
        load_data     =  load_kemerovo_data,
        load_weather  =  load_weather_features_kem,
        loss_kind="hybrid",  # "hybrid" | "asymmetric"
        best_variant="K_G+solar",  # переопределяет FINAL_VARIANT в train_pipeline
        blend_mode="median",  # "median" | "weighted"
        w_nhits=None,  # число, только если blend_mode="weighted"
    )

elif REGION == "khakasia":
    from src.data_loader_rusal import load_khakasia_data
    from src.weather_features import load_weather_features_hak
    REGION_CFG = dict(
        key           = "khakasia",
        db_file       = Path("data/khakasia_load.sqlite"),
        weather_file  = Path("data/multicity_weather_features_khakassia.csv"),
        flow_db_file  = Path("data/overflow_flows.sqlite"),
        flow_region   = "Кемеровская область",
        artifact_dir  = Path("outputs/nhits_hak_physical_final"),
        output_dir    = Path("outputs/nhits_hak_physical_eval"),
        cities        = ["abakan", "chernogorsk", "sayanogorsk",
                         "sorsk", "abaza",
                         "shira"],
        rad_col       = "weather_shortwave_radiation_abakan",
        unique_id     = "hak",
        load_data     =  load_khakasia_data,
        load_weather  =  load_weather_features_hak,
        loss_kind="asymmetric",  # "hybrid" | "asymmetric"
        best_variant="K_G+solar",  # переопределяет FINAL_VARIANT в train_pipeline
        blend_mode="weighted",
        w_nhits=0.1,
    )


else:
    raise ValueError(f"Неизвестный REGION: {REGION!r}")