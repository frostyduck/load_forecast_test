# physical_universal.py
# physical_universal.py
"""
Универсальный пайплайн Physical NHITS-BiTCN.

  REGION = "irkutsk" | "krasnoyarsk" | "kuzbass"
  MODE   = "train"   — обучение + сохранение артефактов
           "forecast" — прогноз на октябрь из сохранённых артефактов
"""
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")

import sqlite3
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import optuna

import neuralforecast
from neuralforecast import _serialization
from sklearn.decomposition import PCA
from neuralforecast import NeuralForecast, register_loss
from neuralforecast.models import NHITS, BiTCN, TiDE
from neuralforecast.auto import AutoNHITS
from neuralforecast.losses.pytorch import MAE

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.peak_loss import PeakAwareLoss
from src.physics_loss import (
    PhysicsConstrainedLossNorm,
    HybridCSMPhysicsLoss,
    AsymmetricHybridCSMPhysicsLoss,
)


from src.regions_physical import REGION, REGION_CFG   # REGION из шапки переопределится, но так понятнее

# ═══════════════════════════════════════════════════════════════════
REGION = REGION       # "irkutsk" | "krasnoyarsk" | "kuzbass" | "khakasia"
MODE   = "train"      # "train" | "forecast"
# ═══════════════════════════════════════════════════════════════════



# Короткие алиасы
load_region_data = REGION_CFG["load_data"]
load_weather     = REGION_CFG["load_weather"]
DB_FILE          = REGION_CFG["db_file"]
WEATHER_FILE     = REGION_CFG["weather_file"]
FLOW_DB_FILE     = REGION_CFG["flow_db_file"]
KRAS_CODE        = REGION_CFG["flow_region"]
CITIES           = REGION_CFG["cities"]
UID              = REGION_CFG["unique_id"]

ARTIFACT_DIR = REGION_CFG["artifact_dir"]
OUT          = REGION_CFG["output_dir"]

# ── Общие константы ────────────────────────────────────────────────
TRAIN_CUTOFF = pd.Timestamp("2026-09-30 23:00")
TEST_START   = pd.Timestamp("2026-10-01")
TEST_END     = pd.Timestamp("2026-10-31 23:00")
VAL_START    = pd.Timestamp("2025-10-01")
VAL_END      = pd.Timestamp("2025-12-31 23:00")

ISSUE_HOUR, DELAY_H = 6, 2
H = 48
INPUT = 7 * 24
CTX_SLOTS = 30 * 24
SEEDS = (42, 7, 123)

SO_CAL_DAYS = 720
ATS_LAG = 40
LEVEL_N = 5
N_FLOW_PAIRS = 3
FLOW_HOUR_OFFSET = 1

LOSS_MODE = "physics"     # "physics" | "peak"
BASE_PARAMS = "old"     # "old" | "tuned"


PEAK_KW = dict(lambda_shape=0.5, lambda_peak=0.2, tau=0.25, lags=(1, 2, 3, 6))
EXTRA = ("BiTCN", )

METRIC_LIMITS = {"MAE_MW": 125.0, "RMSE_MW": 160.0, "MAPE_pct": 5.0, "Ramp_MAE_MW": 100.0}
CSM_WINDOWS = [(4, 7), (11, 16)]
csm_hours = [h for a, b in CSM_WINDOWS for h in range(a, b + 1)]

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
BEST_FILE = ARTIFACT_DIR / "best_params.json"

print(f"REGION={REGION} ({UID}), MODE={MODE}")
print(f"ARTIFACT_DIR={ARTIFACT_DIR.resolve()}")
print(f"OUT={OUT.resolve()}")


# ═══════════════════════════════════════════════════════════════════
# 1. ДАННЫЕ
# ═══════════════════════════════════════════════════════════════════
def build_dataframe():
    raw = load_region_data(str(DB_FILE))
    if "timestamp" in raw.columns:
        raw = raw.set_index(pd.to_datetime(raw["timestamp"])).drop(columns="timestamp")
    raw.index = pd.to_datetime(raw.index)
    raw.index.name = "ts"
    raw = raw.rename(columns={
        "weather_temperature_2m": "temp",
        "weather_apparent_temperature": "apparent_temp",
        "weather_cloud_cover": "cloud_cover",
        "average_price": "price",
    })
    price_cols = ["price"] if "price" in raw.columns else []
    core = ["actual_consumption", "actual_consumption_raw", "temp"]
    s = raw[core + price_cols].apply(pd.to_numeric, errors="coerce")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    # Вместо s[core].interpolate(...) и .bfill():
    s = s.reset_index()
    s = fill_causal(s, core, TRAIN_CUTOFF)
    if price_cols:
        # Для цены сначала лаг на 24 часа назад, затем строгий ffill
        s["price"] = s["price"].fillna(s["price"].shift(24))
        s = fill_causal(s, price_cols, TRAIN_CUTOFF)
    df = s

    df["ds"] = np.arange(len(df))
    df["unique_id"] = UID

    h, dow = df["ts"].dt.hour, df["ts"].dt.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * h / 24)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * dow / 7)

    work_days = pd.DatetimeIndex(df["ts"].dt.normalize().unique()).sort_values()
    gap = pd.Series(work_days, index=work_days).diff().dt.days.fillna(1)
    df["after_break"] = df["ts"].dt.normalize().map(gap > 1).astype(float)

    doy = df["ts"].dt.dayofyear
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    t_day = df.groupby(df["ts"].dt.normalize())["temp"].transform("mean")
    t5 = t_day.groupby(df["ts"].dt.normalize()).first().rolling(5, min_periods=1).mean()
    df["heat_on"] = (df["ts"].dt.normalize().map(t5) < 8).astype(float)
    df["hdd_heat"] = np.maximum(18 - df["temp"], 0) * df["heat_on"]
    df["cdd"] = np.maximum(df["temp"] - 22, 0)

    # Погода по городам
    wc = load_weather(str(WEATHER_FILE))
    wc["ts"] = pd.to_datetime(wc["timestamp"])
    wc = wc.drop_duplicates("ts", keep="last")
    city_cols = [f"weather_temp_{c}" for c in CITIES if f"weather_temp_{c}" in wc.columns]
    rad_cols  = [REGION_CFG["rad_col"]] if REGION_CFG["rad_col"] in wc.columns else []
    reg_cols  = [c for c in ["weather_temp_region_mean", "weather_temp_region_spread"]
                 if c in wc.columns]
    w_cols = [c for c in city_cols + rad_cols + reg_cols if c not in df.columns]
    df = df.merge(wc[["ts"] + w_cols], on="ts", how="left", validate="one_to_one")
    df[w_cols] = df[w_cols].interpolate(limit=3, limit_area="inside").ffill().bfill()

    city_pcs = []
    if len(city_cols) >= 2:
        pca = PCA(n_components=2).fit(df.loc[df["ts"] <= TRAIN_CUTOFF, city_cols])
        df[["city_pc1", "city_pc2"]] = pca.transform(df[city_cols])
        city_pcs = ["city_pc1", "city_pc2"]
        print("PCA городов:", pca.explained_variance_ratio_.round(3))

    # Перетоки
    flow_cols = []
    try:
        with sqlite3.connect(FLOW_DB_FILE) as con:
            fl = pd.read_sql_query("SELECT d, hour, src, dst, mw FROM flows", con)
        fl["ts"] = (pd.to_datetime(fl["d"]).dt.normalize()
                    + pd.to_timedelta(fl["hour"].astype(int) - FLOW_HOUR_OFFSET, unit="h"))
        fl = fl[(fl["src"] == KRAS_CODE) | (fl["dst"] == KRAS_CODE)].copy()
        if not fl.empty:
            fl["signed"] = np.where(fl["dst"] == KRAS_CODE, fl["mw"], -fl["mw"])
            fl["pair"] = np.where(fl["dst"] == KRAS_CODE, fl["src"], fl["dst"])
            wide = fl.pivot_table(index="ts", columns="pair", values="signed", aggfunc="sum")
            top = wide.loc[wide.index <= TRAIN_CUTOFF].std().sort_values(ascending=False).index[:N_FLOW_PAIRS]
            flows = wide[top].add_prefix("flow_")
            flows["flow_net"] = wide.sum(axis=1, min_count=1)
            flow_cols = list(flows.columns)
            df = df.merge(flows.reset_index(), on="ts", how="left", validate="one_to_one")
            df[flow_cols] = df[flow_cols].interpolate(limit=3, limit_area="inside").ffill().bfill()
            print("Перетоки:", flow_cols)
        else:
            print(f"[flow] нет перетоков для {KRAS_CODE}")
    except Exception as e:
        print(f"[flow] пропускаю: {e}")

    # Калибровка СО → АТС
    m = (df["ts"] <= TRAIN_CUTOFF) & (df["ts"] > TRAIN_CUTOFF - pd.Timedelta(days=SO_CAL_DAYS))
    a, b = np.polyfit(df.loc[m, "actual_consumption_raw"], df.loc[m, "actual_consumption"], 1)
    so_lin = a * df["actual_consumption_raw"] + b
    day = df["ts"].dt.normalize()
    if LEVEL_N:
        resid = (df["actual_consumption"] - so_lin).groupby(day).mean()
        level = resid.rolling(LEVEL_N).mean().shift(ATS_LAG)
        df["so_cal"] = so_lin + day.map(level).fillna(0)
    else:
        df["so_cal"] = so_lin
    print(f"Калибровка СО→АТС: a={a:.4f}, b={b:.1f}")

    data = df.copy()
    data["y"] = np.where(data["ts"] <= TRAIN_CUTOFF, data["actual_consumption"], data["so_cal"])

    # ── 1. Тепловая инерция и перепады температуры (только по прошлому!) ──
    data["temp_roll_24"] = data["temp"].rolling(24, min_periods=1).mean()
    data["temp_roll_72"] = data["temp"].rolling(72, min_periods=1).mean()
    data["temp_diff_24"] = data["temp"].diff(24).fillna(0.0)
    data["temp_diff_3"] = data["temp"].diff(3).fillna(0.0)
    data["temp_eff"] = 0.6 * data["temp"] + 0.4 * data["temp_roll_24"]
    data["hdd_eff"] = np.maximum(18.0 - data["temp_eff"], 0.0) * data["heat_on"]

    # ── 2. Освещенность (важно для сдвига вечернего пика ЧСМ) ────────────
    REGION_COORDS = {
        "irkutsk": (52.29, 104.28),
        "krasnoyarsk": (56.01, 92.87),
        "kuzbass": (55.35, 86.09),
        "khakasia": (53.72, 91.43),
    }
    lat, lon = REGION_COORDS.get(REGION, (52.29, 104.28))
    data = add_solar_features(data, lat_deg=lat, lon_deg=lon)

    # ── 3. Детализация календаря и окон ЧСМ ───────────────────────────────
    dow = data["ts"].dt.dayofweek
    hr = data["ts"].dt.hour
    data["is_monday"] = (dow == 0).astype(float)
    data["is_friday"] = (dow == 4).astype(float)
    data["is_weekend"] = (dow >= 5).astype(float)
    data["is_csm_win"] = hr.isin(csm_hours).astype(float)

    # ── 4. Безопасные якоря профиля и относительная форма суток ─────────
    # Минимальный безопасный лаг: горизонт прогноза + задержка публикации факта + запас
    safe_lag = H + DELAY_H
    y_safe = data["y"].shift(safe_lag)

    # Недельные лаги (1..4 недели назад — всегда >= 168 ч, что больше safe_lag)
    w_lags = pd.concat([data["y"].shift(168 * k) for k in (1, 2, 3, 4)], axis=1)
    data["y_dow_hour_med4w"] = w_lags.median(axis=1).fillna(y_safe).fillna(data["y"])
    data["y_level_7d"] = y_safe.rolling(168, min_periods=1).mean().fillna(data["y"])

    # ── sample_weight: усилить часы окон ЧСМ ──────────────────────
    data["sample_weight"] = 1.0
    data.loc[data["ts"].dt.hour.isin(csm_hours), "sample_weight"] = 10.0

    # Признак 1: Эталонная относительная форма суток (без привязки к общему уровню)
    # Считаем среднесуточный уровень по тем же 4 недельным лагам
    w_day_means = pd.concat([
        data["y"].groupby(data["ts"].dt.normalize()).transform("mean").shift(168 * k)
        for k in (1, 2, 3, 4)
    ], axis=1)
    day_mean_med4w = w_day_means.median(axis=1).fillna(data["y_level_7d"]).replace(0, np.nan)
    data["y_hour_ratio_4w"] = (data["y_dow_hour_med4w"] / day_mean_med4w).fillna(1.0)

    # Признак 2: Внутрисуточный перепад температуры относительно утреннего выпуска (06:00)
    # Используем temp_06h текущих суток — для futr_exog это прогноз на утро и день тех же суток
    temp_06 = data["temp"].where(data["ts"].dt.hour == ISSUE_HOUR)
    temp_06_day = temp_06.groupby(data["ts"].dt.normalize()).transform("first")
    # Если для каких-то суток 06:00 пропущено — берем первую доступную температуру суток
    temp_06_day = temp_06_day.fillna(data.groupby(data["ts"].dt.normalize())["temp"].transform("first"))
    data["temp_change_from_morning"] = (data["temp"] - temp_06_day).fillna(0.0)

    return data, work_days, city_pcs, rad_cols, reg_cols, flow_cols, price_cols, (a, b)


def fill_causal(df, cols, cutoff_ts=TRAIN_CUTOFF):
    """Заполняет пропуски строго без заглядывания из теста в трейн и без bfill в тесте."""
    if not cols:
        return df
    tr_mask = df["ts"] <= cutoff_ts
    # 1. Внутри train: интерполяция только внутри, затем ffill, и bfill только на самом старте истории
    df.loc[tr_mask, cols] = (
        df.loc[tr_mask, cols]
        .interpolate(limit=3, limit_area="inside")
        .ffill()
        .bfill()
    )
    # 2. После TRAIN_CUTOFF: никаких bfill! Только ffill из последних известных значений
    # (для погодного прогноза в futr_exog интерполяция допустима, если весь прогноз на 48ч уже выдан)
    df.loc[~tr_mask, cols] = (
        df.loc[~tr_mask, cols]
        .interpolate(limit=3, limit_area="inside")
        .ffill()
    )
    # Если на самой границе остались NaN, подтягиваем последнее значение из train
    df[cols] = df[cols].ffill()
    return df


def add_solar_features(df, lat_deg=52.3, lon_deg=104.3):
    """Расчет высоты солнца и флага темноты для учета освещенности без внешних пакетов."""
    # Переводим локальное время в UTC (для Иркутска UTC+8, Красноярска/Кузбасса/Хакасии UTC+7)
    tz_offset = 8.0 if lon_deg > 98.0 else 7.0
    utc_ts = df["ts"] - pd.to_timedelta(tz_offset, unit="h")
    doy = utc_ts.dt.dayofyear.to_numpy(dtype=float)
    hour_utc = (utc_ts.dt.hour + utc_ts.dt.minute / 60.0).to_numpy(dtype=float)

    # Склонение солнца и уравнение времени (приближение Спенсера)
    gamma = 2.0 * np.pi * (doy - 1.0) / 365.0
    decl = (0.006918 - 0.399912 * np.cos(gamma) + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2 * gamma) + 0.000907 * np.sin(2 * gamma))
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(gamma) - 0.032077 * np.sin(gamma)
                       - 0.014615 * np.cos(2 * gamma) - 0.040849 * np.sin(2 * gamma))

    time_offset = eqtime + 4.0 * lon_deg
    tst = hour_utc * 60.0 + time_offset
    ha = np.deg2rad((tst / 4.0) - 180.0)
    lat = np.deg2rad(lat_deg)

    sin_elev = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(ha)
    elev_deg = np.rad2deg(np.arcsin(np.clip(sin_elev, -1.0, 1.0)))

    df["solar_elev"] = elev_deg
    df["is_dark"] = (elev_deg < -0.833).astype(float)
    # Признак 3: Плавный фактор гражданских сумерек (от +6° до -6° высоты солнца)
    # 0.0 = светло, 1.0 = полная темнота, 0..1 = активное включение освещения
    df["twilight_factor"] = np.clip((6.0 - elev_deg) / 12.0, 0.0, 1.0)
    return df

# ═══════════════════════════════════════════════════════════════════
# 2. ФИЗИЧЕСКИЙ ЛОСС И ПРЕДЕЛЫ
# ═══════════════════════════════════════════════════════════════════
def build_physics_loss(data):
    tr = data[data["ts"] <= TRAIN_CUTOFF].copy()
    same_day = tr["ts"].dt.normalize().eq(tr["ts"].shift().dt.normalize())
    ramp = tr["y"].diff().abs()[same_day]
    ramp_limit = float(ramp.quantile(0.99))
    capacity = float(tr["y"].max() * 1.05)

    # Типичный разброс нагрузки внутри 6-часового окна (для калибровки softmax tau)
    win_std = float(tr["y"].rolling(6).std().median())
    tau_mw = max(win_std * 0.5, 10.0)

    print(f"Рампы: p99={ramp_limit:.0f}, CAPACITY={capacity:.0f}, tau_mw={tau_mw:.1f}")
    loss_kind = REGION_CFG.get("loss_kind", "hybrid")
    common_kw = dict(
        ramp_limit_mw=ramp_limit,
        capacity_mw=capacity,
        scale_mw=win_std,
        lambda_ramp=0.03,
        lambda_cap=0.02,
        lambda_rank=0.25,
        lambda_peak=0.15,
        tau_mw=tau_mw,
        win_len=6,
    )
    if loss_kind == "asymmetric":
        print(f"Loss: AsymmetricHybridCSMPhysicsLoss (α_under=2.0, λ_asym=0.5)")
        loss = AsymmetricHybridCSMPhysicsLoss(
            **common_kw, lambda_asym=0.5, alpha_under=2.0, alpha_over=1.0,
        )
    else:
        print(f"Loss: HybridCSMPhysicsLoss")
        loss = HybridCSMPhysicsLoss(**common_kw)
    return loss, ramp_limit, capacity


# ═══════════════════════════════════════════════════════════════════
# 3. VARIANTS
# ═══════════════════════════════════════════════════════════════════
def build_variants(data, city_pcs, rad_cols, reg_cols, price_cols):
    CAL = [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "after_break", "is_monday", "is_friday", "is_weekend", "is_csm_win"
    ]
    SEASON = ["doy_sin", "doy_cos", "heat_on", "hdd_heat", "cdd"]
    THERMAL = [
        "temp_roll_24", "temp_roll_72", "temp_diff_24", "temp_diff_3", "hdd_eff",
        "temp_change_from_morning",  # <-- добавили
    ]
    SOLAR = ["solar_elev", "is_dark"]
    ANCHORS = ["y_dow_hour_med4w", "y_level_7d"]

    B = ["temp"] + city_pcs + CAL
    V = {
        "A_temp":          (["temp"] + CAL, []), # наиболее удачно подходит для Иркутской области (ЧСМ 82% на октябре 2026)
        "B_city_pca":      (B, []),
        "C_region":        (reg_cols + CAL, []),
        "D_B+rad":         (B + rad_cols, []),
        "E_B+flow_net":    (B, ["flow_net"]),
        "F_B+flow+price":  (B, ["flow_net"] + price_cols),
        "G_D+season":      (B + rad_cols + SEASON, []),
        "H_A+season":      (["temp"] + CAL + SEASON, []),
        "I_D+heat":        (B + rad_cols + ["heat_on", "hdd_heat", "cdd"], []),
        # ── Новые наборы признаков ──
        "J_G+thermal":     (B + rad_cols + SEASON + THERMAL, []),
        "K_G+solar":       (B + rad_cols + SEASON + SOLAR, []), # наиболее удачно подходит для Кузбаса (ЧСМ 82% на октябре 2026), Хакасии (ЧСМ 63.6% на октябре 2026)
        "L_G+anchors":     (B + rad_cols + SEASON + ANCHORS, []), # наиболее удачно подходит для Красноярского края (ЧСМ 55% на октябре 2026)
        "M_FULL_physics":  (B + rad_cols + SEASON + THERMAL + SOLAR + ANCHORS, []),
        "N_CSM_shape": (
            B + rad_cols + SEASON + [
                "temp_change_from_morning",
                "twilight_factor",
                "y_hour_ratio_4w",
            ],
            [],
        ),
    }
    return {k: ([c for c in f if c in data.columns], [c for c in h if c in data.columns])
            for k, (f, h) in V.items()}


# ═══════════════════════════════════════════════════════════════════
# 4. ОКНА И ПРОГНОЗ
# ═══════════════════════════════════════════════════════════════════
def make_windows(d, futr, hist, start, end, work_days):
    ts = pd.DatetimeIndex(d["ts"])
    ctx_cols = ["unique_id", "ds", "y"] + futr + hist
    fut_cols = ["unique_id", "ds"] + futr
    days = work_days[(work_days >= start.normalize()) & (work_days <= end.normalize())]
    ctxs, futs, meta = [], [], {}
    for T in days:
        i = work_days.get_loc(T)
        if i == 0:
            continue
        issue = work_days[i - 1] + pd.Timedelta(hours=ISSUE_HOUR)
        cutoff = issue - pd.Timedelta(hours=DELAY_H)
        last = ts.searchsorted(cutoff, side="right") - 1
        end_T = ts.searchsorted(T + pd.Timedelta(days=1), side="left") - 1
        if last < INPUT:
            continue
        if end_T - last > H:
            raise ValueError(f"{T:%d.%m}: H не покрывает сутки T")
        uid = f"w{T:%Y%m%d}"
        ctx = d.iloc[max(0, last - CTX_SLOTS + 1): last + 1][ctx_cols].copy()
        fut = d.iloc[last + 1: last + 1 + H][fut_cols].copy()
        if len(fut) < H:
            pad = pd.DataFrame([fut.iloc[-1]] * (H - len(fut)))
            pad["ds"] = np.arange(last + 1 + len(fut), last + 1 + H)
            fut = pd.concat([fut, pad], ignore_index=True)
        ctx["unique_id"] = uid
        fut["unique_id"] = uid
        fut["ds"] = fut["ds"].astype(int)
        ctxs.append(ctx); futs.append(fut)
        meta[uid] = (T, issue, cutoff)
    if not ctxs:
        raise ValueError(f"Нет выпусков в периоде {start:%d.%m}–{end:%d.%m}.")
    return pd.concat(ctxs, ignore_index=True), pd.concat(futs, ignore_index=True), meta


def predict_windows(nf, d, futr, hist, slot2ts, atc, start, end, work_days,
                    blend_weights=None):
    ctx, fut, meta = make_windows(d, futr, hist, start, end, work_days)
    p = nf.predict(df=ctx, futr_df=fut)
    if "unique_id" not in p.columns or "ds" not in p.columns:
        p = p.reset_index()
    p["target_time"] = p["ds"].astype(int).map(slot2ts)
    p["T"] = p["unique_id"].map({u: v[0] for u, v in meta.items()})
    p = p[p["target_time"].dt.normalize() == p["T"]].copy()

    # Все отдельные колонки предсказаний (NHITS_42, NHITS_7, NHITS_123, TiDE, BiTCN)
    nhits_cols = [c for c in p.columns if c.startswith("NHITS")]
    extra_cols = [m for m in EXTRA if m in p.columns]
    all_member_cols = nhits_cols + extra_cols

    groups = {"NHITS": nhits_cols, **{m: [m] for m in extra_cols}}
    per_model = pd.DataFrame({k: p[v].mean(axis=1) for k, v in groups.items() if v})

    blend_mode = REGION_CFG.get("blend_mode", "median")
    w_nh = REGION_CFG.get("w_nhits", None)

    if (blend_mode == "weighted"
            and w_nh is not None
            and "NHITS" in per_model.columns
            and "BiTCN" in per_model.columns):
        blended = float(w_nh) * per_model["NHITS"] + (1.0 - float(w_nh)) * per_model["BiTCN"]
        print(f"blend: weighted  W_NHITS={w_nh:.2f}")
    else:
        blended = per_model.median(axis=1)
        print(f"blend: median")

    out = pd.DataFrame({
        "target_time": p["target_time"].to_numpy(),
        "issue_time":  p["unique_id"].map({u: v[1] for u, v in meta.items()}).to_numpy(),
        "cutoff":      p["unique_id"].map({u: v[2] for u, v in meta.items()}).to_numpy(),
        "forecast_MW": blended.to_numpy(),
        "seed_std_MW": (p[nhits_cols].std(axis=1).to_numpy() if len(nhits_cols) > 1
                        else np.zeros(len(p))),
        **{f"fc_{k}": per_model[k].to_numpy() for k in per_model},
    })

    # ── Ранговое голосование ансамбля внутри окон ЧСМ каждого дня ──────
    # Каждая модель (все сиды NHITS + TiDE + BiTCN) ранжирует часы ЧСМ внутри дня
    day_key = out["target_time"].dt.normalize()
    in_csm = out["target_time"].dt.hour.isin(csm_hours)

    # Считаем средний ранг каждого часа по всем членам ансамбля (выше = ближе к пику)
    ranks_df = pd.DataFrame(index=out.index)
    for col in all_member_cols:
        # Ранжируем только внутри часов ЧСМ каждого дня (остальные часы = 0)
        s = pd.Series(p[col].to_numpy(), index=out.index)
        ranks_df[col] = s.where(in_csm).groupby(day_key).rank(ascending=True, method="average").fillna(0.0)

    # Итоговый консенсус-балл часа для выбора ЧСМ (от 0 до N_csm_hours)
    out["csm_vote_score"] = ranks_df.mean(axis=1)
    # Итоговое место часа в окне ЧСМ по мнению ансамбля (1 = главный кандидат в ЧСМ)
    out["csm_pred_rank"] = (
        out["csm_vote_score"].where(in_csm)
        .groupby(day_key)
        .rank(ascending=False, method="min")
    )

    if atc is not None:
        out["atc"] = out["target_time"].map(atc)
        out = out.dropna(subset=["atc"])
    out["lead_h"] = ((out["target_time"] - out["issue_time"]) / pd.Timedelta(hours=1)).astype(int)
    return out.sort_values("target_time").reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════
# 5. МЕТРИКИ И ЧСМ
# ═══════════════════════════════════════════════════════════════════
def day_metrics(g):
    g = g.sort_values("target_time")
    y, p = g["atc"].to_numpy(float), g["forecast_MW"].to_numpy(float)
    e = p - y
    return pd.Series({
        "n_hours": len(g),
        "MAE_MW": np.abs(e).mean(), "RMSE_MW": np.sqrt((e ** 2).mean()),
        "MAPE_pct": 100 * (np.abs(e) / y).mean(),
        "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "Ramp_MAE_MW": np.abs(np.diff(p) - np.diff(y)).mean(),
        "bias_MW": e.mean(),
    })


def summary(fc):
    e = fc["forecast_MW"] - fc["atc"]
    daily = fc.groupby(fc["target_time"].dt.date).apply(day_metrics, include_groups=False)
    return {
        "MAE_MW": e.abs().mean(), "RMSE_MW": np.sqrt((e ** 2).mean()),
        "MAPE_pct": 100 * (e.abs() / fc["atc"]).mean(),
        "Ramp_MAE_MW": daily["Ramp_MAE_MW"].mean(),
        "bias_MW": e.mean(), "n_days": len(daily),
        **csm_metrics(fc),
    }


def _peak_hour(g, col, hours=None):
    s = g if hours is None else g[g["hour"].isin(hours)]
    return int(s.loc[s[col].idxmax(), "hour"])


def _peak_hours_top2(g, col, hours=None):
    s = g if hours is None else g[g["hour"].isin(hours)]
    top = s.sort_values(col, ascending=False)["hour"].to_numpy()
    if len(top) == 0: return None, None
    if len(top) == 1: return int(top[0]), int(top[0])
    return int(top[0]), int(top[1])


def csm_table(fc):
    ev = fc.assign(date=fc["target_time"].dt.date, hour=fc["target_time"].dt.hour)
    rows = []
    for d, g in ev.groupby("date"):
        if len(g) != 24:
            continue
        t1, t2 = _peak_hours_top2(g, "forecast_MW", csm_hours)
        rows.append({"date": d,
                     "fact_csm": _peak_hour(g, "atc", csm_hours),
                     "fact_max": _peak_hour(g, "atc"),
                     "nhits_csm": t1, "nhits_csm_top2": t2,
                     "nhits_max": _peak_hour(g, "forecast_MW")})
    return pd.DataFrame(rows)


def csm_metrics(fc):
    csm = csm_table(fc)
    e_c = (csm["nhits_csm"] - csm["fact_csm"]).abs()
    e_m = (csm["nhits_max"] - csm["fact_max"]).abs()
    hit1 = csm["nhits_csm"] == csm["fact_csm"]
    hit2 = csm["nhits_csm_top2"] == csm["fact_csm"]
    hit_any = hit1 | hit2
    return {
        "CSM_hit_pct":      100 * hit1.mean(),
        "CSM_hit_top2_pct": 100 * hit_any.mean(),
        "CSM_pm1_pct":      100 * (e_c <= 1).mean(),
        "CSM_err_h":        e_c.mean(),
        "Max_pm1_pct":      100 * (e_m <= 1).mean(),
        "Max_err_h":        e_m.mean(),
        "CSM_days":         len(csm),
    }


def plot_csm(fc, csm, out_dir, tag="", ncols=5):
    out_dir = Path(out_dir)
    csm = csm.copy()

    # 1. Определяем статусы (Топ-1, Топ-2, Промах)
    csm["status"] = np.select(
        [csm["nhits_csm"] == csm["fact_csm"], csm["nhits_csm_top2"] == csm["fact_csm"]],
        ["top1", "top2"], "miss")

    colors = {"top1": "#2ca02c", "top2": "#ff9f1c", "miss": "#d62728"}
    labels = {"top1": "Топ-1", "top2": "Топ-2", "miss": "Промах"}

    n = len(csm)
    sh = {k: 100 * (csm["status"] == k).mean() for k in colors}
    head = (f"{tag}  ЧСМ: топ-1 {sh['top1']:.0f}%, топ-1/2 {sh['top1'] + sh['top2']:.0f}%, "
            f"промах {sh['miss']:.0f}% ({n} дн.)")

    # Подготовка общих данных для графиков
    ev = (fc.assign(date=fc["target_time"].dt.date, hour=fc["target_time"].dt.hour)
          .sort_values("target_time").reset_index(drop=True))
    ev = ev[ev["date"].isin(set(csm["date"]))].reset_index(drop=True)
    ev["x"] = np.arange(len(ev))
    pos = ev.set_index(["date", "hour"])["x"]

    # ═══════════════════════════════════════════════════════════════
    # РИС. 1: Общий таймлайн месяца
    # ═══════════════════════════════════════════════════════════════
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(17, 8.5), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.05})

    for d in csm["date"]:
        for a, b in CSM_WINDOWS:
            ax1.axvspan(pos[(d, a)] - .5, pos[(d, b)] + .5, color="0.92", lw=0, zorder=0)
            ax2.axvspan(pos[(d, a)] - .5, pos[(d, b)] + .5, color="0.95", lw=0, zorder=0)
        ax1.axvline(pos[(d, 0)] - .5, color="0.75", lw=.6, zorder=1)
        ax2.axvline(pos[(d, 0)] - .5, color="0.75", lw=.6, zorder=1)

    ax1.plot(ev["x"], ev["atc"], color="k", lw=1.3, label="Факт (АТС)", zorder=3)
    ax1.plot(ev["x"], ev["forecast_MW"], color="tab:blue", lw=1.3, label="Прогноз", zorder=3)

    for _, r in csm.iterrows():
        xf = pos[(r.date, r.fact_csm)]
        x1 = pos[(r.date, r.nhits_csm)]
        x2 = pos[(r.date, r.nhits_csm_top2)]

        ax1.scatter(xf, ev.at[xf, "atc"], s=60, color=colors[r.status], edgecolor="k", zorder=6)
        ax1.scatter(x1, ev.at[x1, "forecast_MW"], marker="v", s=45, color="tab:blue", edgecolor="k", zorder=6)
        ax1.scatter(x2, ev.at[x2, "forecast_MW"], marker="v", s=45, facecolor="none", edgecolor="tab:blue", zorder=6)

        xm = pos[(r.date, 12)]
        ax2.axvspan(pos[(r.date, 0)] - .5, pos[(r.date, 23)] + .5, ymin=0, ymax=.06,
                    color=colors[r.status], lw=0)
        ax2.scatter(xm, r.fact_csm, s=55, color=colors[r.status], edgecolor="k", zorder=5)
        ax2.scatter(xm, r.nhits_csm, marker="v", s=40, color="tab:blue", edgecolor="k", zorder=6)
        ax2.scatter(xm, r.nhits_csm_top2, marker="v", s=40, facecolor="none", edgecolor="tab:blue", zorder=6)

    ax1.set_ylabel("Потребление, МВт")
    ax1.set_title(head)
    ax1.grid(alpha=.3, axis="y")

    leg = [Line2D([], [], color="k", lw=1.3, label="Факт (АТС)"),
           Line2D([], [], color="tab:blue", lw=1.3, label="Прогноз"),
           Patch(color="0.92", label="Окна ЧСМ СО ЕЭС"),
           Line2D([], [], marker="v", ls="", color="tab:blue", mec="k", label="Прогноз топ-1"),
           Line2D([], [], marker="v", ls="", mfc="none", mec="tab:blue", label="Прогноз топ-2")]
    leg += [Line2D([], [], marker="o", ls="", color=c, mec="k", label=f"Факт ЧСМ: {labels[k]}")
            for k, c in colors.items()]
    ax1.legend(handles=leg, ncol=4, fontsize=8, loc="upper left", framealpha=.9)

    ax2.set_ylabel("Час ЧСМ")
    ax2.set_yticks(csm_hours)
    ax2.set_ylim(min(csm_hours) - 1, max(csm_hours) + 1)
    ax2.grid(alpha=.3, axis="y")
    ax2.set_xticks([pos[(d, 12)] for d in csm["date"]])
    ax2.set_xticklabels([pd.Timestamp(d).strftime("%d.%m") for d in csm["date"]],
                        rotation=90, fontsize=8)
    ax2.set_xlim(-1, len(ev))

    fig.savefig(out_dir / "csm_timeline.png", dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / "csm_timeline.pdf", bbox_inches="tight")
    plt.close(fig)

    # ═══════════════════════════════════════════════════════════════
    # РИС. 2: Сетка суточных профилей
    # ═══════════════════════════════════════════════════════════════
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.4 * nrows),
                             sharex=True, squeeze=False)

    for ax, (_, r) in zip(axes.flat, csm.iterrows()):
        g = ev[ev["date"] == r.date].set_index("hour")
        for a, b in CSM_WINDOWS:
            ax.axvspan(a - .5, b + .5, color="0.92", lw=0)

        ax.plot(g.index, g["atc"], color="k", lw=1.2)
        ax.plot(g.index, g["forecast_MW"], color="tab:blue", lw=1.2)

        ax.scatter(r.fact_csm, g.at[r.fact_csm, "atc"], s=40,
                   color=colors[r.status], edgecolor="k", zorder=5)
        ax.scatter(r.nhits_csm, g.at[r.nhits_csm, "forecast_MW"], marker="v", s=35,
                   color="tab:blue", edgecolor="k", zorder=5)
        ax.scatter(r.nhits_csm_top2, g.at[r.nhits_csm_top2, "forecast_MW"], marker="v",
                   s=35, facecolor="none", edgecolor="tab:blue", zorder=5)

        ax.set_title(f"{pd.Timestamp(r.date):%d.%m %a}: {labels[r.status]} "
                     f"(ф {r.fact_csm}, п {r.nhits_csm}/{r.nhits_csm_top2})",
                     fontsize=8, color=colors[r.status])
        ax.tick_params(labelsize=7)
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(alpha=.3)

    # Скрываем пустые ячейки, если дней меньше, чем nrows * ncols
    for ax in list(axes.flat)[n:]:
        ax.axis("off")

    fig.suptitle(head + "\nчёрный — факт, синий — прогноз; ▼ топ-1, ▽ топ-2", fontsize=10)
    fig.supxlabel("Час суток")
    fig.supylabel("МВт")
    fig.tight_layout()

    fig.savefig(out_dir / "csm_daily_grid.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Сохраняем таблицу
    csm.to_csv(out_dir / "csm_status.csv", sep="\t", index=False, encoding="utf-8-sig")

    print(f"Графики сохранены: {out_dir / 'csm_timeline.png'} | {out_dir / 'csm_daily_grid.png'}")
    return csm


# ═══════════════════════════════════════════════════════════════════
# 6. ПАРАМЕТРЫ Optuna
# ═══════════════════════════════════════════════════════════════════
FREQS = {"24-12-1": [24, 12, 1], "168-24-1": [168, 24, 1], "4-2-1": [4, 2, 1]}
POOLS = {"2-2-1": [2, 2, 1], "8-4-1": [8, 4, 1], "16-8-1": [16, 8, 1]}
MLPS = {"256x2": [256, 256], "256x3": [256, 256, 256],
        "512x2": [512, 512], "512x3": [512, 512, 512]}


def to_nhits_kw(params):
    return dict(
        input_size=params["input_size"],
        n_freq_downsample=FREQS[params["freq"]],
        n_pool_kernel_size=POOLS[params["pool"]],
        mlp_units=3 * [MLPS[params["mlp"]]],
        dropout_prob_theta=params["dropout"],
        learning_rate=params["lr"],
        max_steps=params["max_steps"],
        batch_size=params["batch_size"],
        windows_batch_size=params["wbs"],
        scaler_type=params["scaler"],
        val_check_steps=50, early_stop_patience_steps=5,
    )



# ═══════════════════════════════════════════════════════════════════
# 7. ОБУЧЕНИЕ
# ═══════════════════════════════════════════════════════════════════
def train_pipeline():
    data, work_days, city_pcs, rad_cols, reg_cols, flow_cols, price_cols, cal = build_dataframe()
    slot2ts = data.set_index("ds")["ts"]
    atc = data.set_index("ts")["actual_consumption"]
    physics_loss, RAMP_LIMIT_MW, CAPACITY_MW = build_physics_loss(data)
    VARIANTS = build_variants(data, city_pcs, rad_cols, reg_cols, price_cols)

    FINAL_VARIANT = REGION_CFG.get("best_variant")
    print(f"FINAL_VARIANT={FINAL_VARIANT}, loss_kind={REGION_CFG.get('loss_kind', 'hybrid')}")
    futr, hist = VARIANTS[FINAL_VARIANT]

    def fit_model(futr, hist, seeds=SEEDS):
        train = data.loc[data["ts"] <= TRAIN_CUTOFF,
                         ["unique_id", "ds", "y", "sample_weight"] + futr + hist]
        bad = train.isna().sum()
        if bad.any():
            raise ValueError(f"Пропуски в обучении: {bad[bad > 0].to_dict()}")

        if BASE_PARAMS == "tuned" and BEST_FILE.exists():
            bp = json.load(open(BEST_FILE, encoding="utf-8"))
            bp["scaler"] = "standard"
            kw = to_nhits_kw(bp)
            lam = bp.get("lambda_ramp", 0.1)
            common_kw = dict(
                ramp_limit_mw=RAMP_LIMIT_MW,
                lambda_ramp=lam,
                lambda_cap=0.05,
                capacity_mw=CAPACITY_MW,
            )
            if REGION_CFG.get("loss_kind", "hybrid") == "asymmetric":
                loss = AsymmetricHybridCSMPhysicsLoss(
                    **common_kw, lambda_asym=0.5, alpha_under=2.0, alpha_over=1.0,
                )
            else:
                loss = HybridCSMPhysicsLoss(**common_kw)
        else:
            kw = dict(input_size=INPUT, scaler_type="robust", max_steps=1000,
                      learning_rate=1e-3, batch_size=64, windows_batch_size=512,
                      val_check_steps=50, early_stop_patience_steps=5)
            loss = physics_loss

        models = [NHITS(h=H, futr_exog_list=futr, hist_exog_list=hist or None,
                        random_seed=s, loss=loss, valid_loss=physics_loss,
                        alias=f"NHITS_{s}", **kw) for s in seeds]
        common = dict(h=H, input_size=INPUT, max_steps=1000, scaler_type="robust",
                      val_check_steps=50, early_stop_patience_steps=5,
                      loss=loss, valid_loss=physics_loss, random_seed=42)
        if "BiTCN" in EXTRA:
            models.append(BiTCN(alias="BiTCN",
                                futr_exog_list=futr, hist_exog_list=hist or None,
                                **common))
        nf = NeuralForecast(models=models, freq=1)
        nf.fit(df=train, val_size=30 * 24)
        return nf

    t0 = time.time()
    nf = fit_model(futr, hist)
    print(f"Обучение: {time.time() - t0:.0f} с")

    fc = predict_windows(nf, data, futr, hist, slot2ts, atc, TEST_START, TEST_END, work_days)
    fc_cols = [c for c in fc.columns if c.startswith("fc_")]

    rows = []
    for c in fc_cols + ["forecast_MW"]:
        m = summary(fc.assign(forecast_MW=fc[c]))
        rows.append({"model": c.replace("fc_", "") if c != "forecast_MW" else "BLEND",
                     "top1,%": m["CSM_hit_pct"], "top1_2,%": m["CSM_hit_top2_pct"],
                     "MAE": m["MAE_MW"]})
    per_tbl = pd.DataFrame(rows).sort_values("top1_2,%", ascending=False)
    print("\nЧСМ по моделям:"); print(per_tbl.round(1).to_string(index=False))
    per_tbl.to_csv(OUT / "csm_per_model.csv", index=False, encoding="utf-8-sig")

    fc.assign(date=fc["target_time"].dt.strftime("%d.%m.%Y"),
              hour=fc["target_time"].dt.hour)[
        ["date","hour","issue_time","cutoff","atc","forecast_MW","seed_std_MW"] + fc_cols
    ].to_csv(OUT / "nhits_oct_atc.csv", index=False, encoding="utf-8-sig")

    daily = (fc.groupby(fc["target_time"].dt.date)
               .apply(day_metrics, include_groups=False).reset_index(names="date"))
    for k, lim in METRIC_LIMITS.items():
        daily[f"{k}_passed"] = daily[k] <= lim
    daily["all_passed"] = daily[[f"{k}_passed" for k in METRIC_LIMITS]].all(axis=1)
    daily.to_csv(OUT / "daily.csv", sep="\t", index=False, encoding="utf-8-sig")

    m = summary(fc)
    print(f"\nИтого: MAE {m['MAE_MW']:.1f}, RMSE {m['RMSE_MW']:.1f}, "
          f"MAPE {m['MAPE_pct']:.2f}%, Ramp {m['Ramp_MAE_MW']:.1f}, "
          f"смещение {m['bias_MW']:+.1f}")
    csm = csm_table(fc)
    csm = plot_csm(fc, csm, OUT, tag=f"{FINAL_VARIANT}, {MODE}, {UID}")
    print(f"\nЧСМ в окнах {CSM_WINDOWS} (дней: {m['CSM_days']}):")
    print(f"  Топ-1:           {m['CSM_hit_pct']:.1f}%")
    print(f"  Топ-1 или топ-2: {m['CSM_hit_top2_pct']:.1f}%  ← критерий заказчика")
    print(f"  ±1 час:          {m['CSM_pm1_pct']:.1f}%")

    # Регистрация кастомной функции потерь
    register_loss(HybridCSMPhysicsLoss)

    # Сохраняем модель и метаданные для forecast-режима
    nf.save(str(ARTIFACT_DIR / "nf_final"), overwrite=True)
    with open(ARTIFACT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "region": REGION, "unique_id": UID,
            "final_variant": FINAL_VARIANT,
            "futr": futr, "hist": hist,
            "loss_mode": LOSS_MODE, "base_params": BASE_PARAMS,
            "loss_kind": REGION_CFG.get("loss_kind", "hybrid"),
            "blend_mode": REGION_CFG.get("blend_mode", "median"),
            "w_nhits": REGION_CFG.get("w_nhits", None),
            "train_cutoff": TRAIN_CUTOFF.isoformat(),
            "csm_windows": CSM_WINDOWS, "csm_hours": csm_hours,
            "issue_hour": ISSUE_HOUR, "delay_h": DELAY_H,
            "input_size": INPUT, "h": H,
            "so_cal": {"a": float(cal[0]), "b": float(cal[1])},

        }, f, ensure_ascii=False, indent=2)
    print(f"\nМодель и metadata сохранены: {ARTIFACT_DIR.resolve()}")


# ═══════════════════════════════════════════════════════════════════
# 8. ПРОГНОЗ
# ═══════════════════════════════════════════════════════════════════
def forecast_pipeline():
    md = json.load(open(ARTIFACT_DIR / "metadata.json", encoding="utf-8"))
    futr, hist = md["futr"], md["hist"]
    print(f"Признаки: futr={len(futr)}, hist={len(hist)}")
    print(f"Variant: {md['final_variant']}")

    # ── восстановить конфиг blend из артефакта, а не из текущего REGION_CFG ──
    REGION_CFG["loss_kind"] = md.get("loss_kind", REGION_CFG.get("loss_kind"))
    REGION_CFG["blend_mode"] = md.get("blend_mode", REGION_CFG.get("blend_mode", "median"))
    REGION_CFG["w_nhits"] = md.get("w_nhits", REGION_CFG.get("w_nhits"))
    print(f"blend: {REGION_CFG['blend_mode']}, "
          f"w_nhits={REGION_CFG['w_nhits']}, "
          f"loss_kind={REGION_CFG['loss_kind']}")

    data, work_days, *_ = build_dataframe()
    slot2ts = data.set_index("ds")["ts"]
    atc = data.set_index("ts")["actual_consumption"]

    nf = NeuralForecast.load(str(ARTIFACT_DIR / "nf_final"))
    fc = predict_windows(nf, data, futr, hist, slot2ts, None,
                         TEST_START, TEST_END, work_days)


    fc.to_csv(OUT / "forecast_physical_oct.csv", index=False, encoding="utf-8-sig")
    print(f"Сохранено: {OUT / 'forecast_physical_oct.csv'}")
    print(f"Часов: {len(fc)}, дней: {fc['target_time'].dt.normalize().nunique()}")
    print(fc.head(10).to_string(index=False))

# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    neuralforecast.register_loss(HybridCSMPhysicsLoss)
    neuralforecast.register_loss(AsymmetricHybridCSMPhysicsLoss)
    if MODE == "train":
        train_pipeline()
    elif MODE == "forecast":
        forecast_pipeline()
    else:
        raise ValueError(f"MODE={MODE!r} — ожидается 'train' или 'forecast'")