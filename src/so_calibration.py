import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def _so_frame(df, col="actual_consumption_raw"):
    s = (df[["timestamp", col]].drop_duplicates("timestamp")
         .set_index("timestamp").sort_index()[col].astype(float))
    full = s.asfreq("h")
    lag1 = full.shift(1).reindex(s.index)
    lag1 = lag1.fillna(s)            # нет прошлого часа (начало ряда / пропуск) → берём текущий
    return pd.DataFrame({"so": s, "so_lag1": lag1, "hour": s.index.hour})


def fit_so_calibration(history, cutoff, window_days=365):
    f = _so_frame(history)
    f["ats"] = history.drop_duplicates("timestamp").set_index("timestamp")["actual_consumption"]
    f = f[(f.index > cutoff - pd.Timedelta(days=window_days)) & (f.index <= cutoff)].dropna()
    coefs = {}
    for h in range(24):
        g = f[f["hour"] == h]
        lr = LinearRegression().fit(g[["so", "so_lag1"]], g["ats"])
        coefs[h] = (float(lr.coef_[0]), float(lr.coef_[1]), float(lr.intercept_))
    return coefs


def apply_so_calibration(df, coefs):
    """Возвращает калиброванный СО, выровненный по строкам df."""
    f = _so_frame(df)
    abc = np.array([coefs[h] for h in f["hour"]])
    cal = abc[:, 0] * f["so"] + abc[:, 1] * f["so_lag1"] + abc[:, 2]
    return df["timestamp"].map(cal)


def fit_so_level_shift(history, cutoff, coefs, level_days=14, by_hour=False):
    """
    Поправка уровня: среднее (АТС − калиброванный СО) за последние level_days
    до cutoff. by_hour=True — отдельная поправка для каждого часа.
    """
    d = history.loc[pd.to_datetime(history["timestamp"]) <= pd.Timestamp(cutoff)].copy()
    d["so_cal"] = apply_so_calibration(d, coefs)
    d["ats"] = pd.to_numeric(d["actual_consumption"], errors="coerce")
    start = pd.Timestamp(cutoff) - pd.Timedelta(days=level_days)
    d = d.loc[(pd.to_datetime(d["timestamp"]) > start) & d["so_cal"].notna() & d["ats"].notna()]
    resid = d["ats"] - d["so_cal"]
    if by_hour:
        return {"by_hour": True,
                "shift": resid.groupby(pd.to_datetime(d["timestamp"]).dt.hour).mean().to_dict()}
    return {"by_hour": False, "shift": float(resid.mean())}


def apply_so_calibration_with_level(history, cal):
    """cal = {"coefs": ..., "level": ...} → откалиброванный СО с поправкой уровня."""
    so = apply_so_calibration(history, cal["coefs"])
    lv = cal.get("level")
    if lv is None:
        return so
    if lv["by_hour"]:
        h = pd.to_datetime(history["timestamp"]).dt.hour
        return so + h.map(lv["shift"]).fillna(0.0).to_numpy()
    return so + lv["shift"]