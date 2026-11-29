# tune_physical.py
"""
Универсальный tune для Physical NHITS-BiTCN.

REGION наследуется из physical_universal (src.regions_physical).
MODE:
  "select"   — прогон всех VARIANTS на OOS-VAL, ранжирование по CSM top2
  "tune"     — AutoNHITS по MAE на OOS-VAL
  "tune_csm" — Optuna по CSM top2 (+λ_ramp) на OOS-VAL
  "compare"  — сравнение loss modes (physics / hybrid / peak) на OOS-VAL

TUNE_CUTOFF = 2025-09-30 → train до Sep 2025,
VAL 2025-10..12 — честный out-of-sample для выбора гиперпараметров.
Финальный physical_universal.train_pipeline учится до 2026-09-30 → тест Oct 2026.
"""
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import optuna

from neuralforecast import NeuralForecast, register_loss
from neuralforecast.models import NHITS, BiTCN
from neuralforecast.auto import AutoNHITS
from neuralforecast.losses.pytorch import MAE

from src.peak_loss import PeakAwareLoss
from src.physics_loss import HybridCSMPhysicsLoss

import physical_universal as pu

# ═══════════════════════════════════════════════════════════════════
MODE = "tune_csm"      # "select" | "tune" | "tune_csm" | "compare"
TUNE_CUTOFF   = pd.Timestamp("2025-09-30 23:00")
VAL_START     = pd.Timestamp("2025-10-01")
VAL_END       = pd.Timestamp("2025-12-31 23:00")
N_TRIALS      = 25
FINAL_VARIANT = "K_G+solar"   # для tune/tune_csm/compare
# ═══════════════════════════════════════════════════════════════════

print(f"tune: REGION={pu.REGION} ({pu.UID}), MODE={MODE}")
print(f"  TUNE_CUTOFF={TUNE_CUTOFF:%Y-%m-%d}, VAL={VAL_START:%Y-%m-%d}..{VAL_END:%Y-%m-%d}")
print(f"  ARTIFACT_DIR={pu.ARTIFACT_DIR.resolve()}")


# ── Данные / variants / loss ──────────────────────────────────────
data, work_days, city_pcs, rad_cols, reg_cols, flow_cols, price_cols, cal = \
    pu.build_dataframe()
slot2ts = data.set_index("ds")["ts"]
atc = data.set_index("ts")["actual_consumption"]

physics_loss, RAMP_LIMIT_MW, CAPACITY_MW = pu.build_physics_loss(data)
VARIANTS = pu.build_variants(data, city_pcs, rad_cols, reg_cols, price_cols)
print(f"VARIANTS: {len(VARIANTS)}; FINAL_VARIANT={FINAL_VARIANT}")


# ── Универсальный fit под разные loss ─────────────────────────────
def fit_model(futr, hist, loss, nhits_kw, seeds=pu.SEEDS):
    train = data.loc[data["ts"] <= TUNE_CUTOFF, ["unique_id", "ds", "y"] + futr + hist]
    bad = train.isna().sum()
    if bad.any():
        raise ValueError(f"Пропуски в обучении: {bad[bad > 0].to_dict()}")

    models = [NHITS(h=pu.H, futr_exog_list=futr, hist_exog_list=hist or None,
                    random_seed=s, loss=loss, valid_loss=MAE(),
                    alias=f"NHITS_{s}", **nhits_kw) for s in seeds]
    common = dict(h=pu.H,
                  input_size=nhits_kw.get("input_size", pu.INPUT),
                  max_steps=nhits_kw.get("max_steps", 1000),
                  scaler_type=nhits_kw.get("scaler_type", "robust"),
                  val_check_steps=50, early_stop_patience_steps=5,
                  loss=loss, valid_loss=MAE(), random_seed=42)
    if "BiTCN" in pu.EXTRA:
        models.append(BiTCN(alias="BiTCN",
                            futr_exog_list=futr, hist_exog_list=hist or None,
                            **common))
    nf = NeuralForecast(models=models, freq=1)
    nf.fit(df=train, val_size=30 * 24)
    return nf


def default_nhits_kw():
    return dict(input_size=pu.INPUT, scaler_type="robust", max_steps=1000,
                learning_rate=1e-3, batch_size=64, windows_batch_size=512,
                val_check_steps=50, early_stop_patience_steps=5)


def eval_on_val(nf, futr, hist):
    fc = pu.predict_windows(nf, data, futr, hist, slot2ts, atc,
                            VAL_START, VAL_END, work_days)
    return fc, pu.summary(fc)


# ── MODE = select ────────────────────────────────────────────────
def run_select(seeds=(42,)):
    res = []
    for name, (futr, hist) in VARIANTS.items():
        print(f"\n=== {name} (futr={len(futr)}, hist={len(hist)}) ===")
        t0 = time.time()
        nf = fit_model(futr, hist, physics_loss, default_nhits_kw(), seeds=seeds)
        _, m = eval_on_val(nf, futr, hist)
        m.update({"variant": name, "n_futr": len(futr), "n_hist": len(hist),
                  "fit_s": int(time.time() - t0)})
        res.append(m)
        print(f"{name}: MAE {m['MAE_MW']:.1f}, top1 {m['CSM_hit_pct']:.0f}%, "
              f"top1/2 {m['CSM_hit_top2_pct']:.0f}%, ±1 {m['CSM_pm1_pct']:.0f}%, "
              f"{m['fit_s']} с")
        del nf
        torch.cuda.empty_cache()

    tbl = pd.DataFrame(res).sort_values(
        ["CSM_hit_top2_pct", "CSM_hit_pct", "MAE_MW"],
        ascending=[False, False, True])
    tbl.to_csv(pu.OUT / "variants_val.csv", index=False, encoding="utf-8-sig")
    print(f"\nТоп-5 (VAL {VAL_START:%m.%Y}–{VAL_END:%m.%Y}):")
    print(tbl.head(5).round(2).to_string(index=False))
    json.dump({"best_variant": tbl["variant"].iloc[0]},
              open(pu.ARTIFACT_DIR / "best_variant.json", "w"), indent=2)
    print(f"Сохранено: {pu.ARTIFACT_DIR/'best_variant.json'}")


# ── MODE = tune (AutoNHITS по MAE) ───────────────────────────────
def nhits_space(futr, hist):
    def config(trial):
        return {
            "input_size": trial.suggest_categorical("input_size", [48, 72, 120, 168, 336]),
            "n_freq_downsample": pu.FREQS[trial.suggest_categorical("freq", list(pu.FREQS))],
            "n_pool_kernel_size": pu.POOLS[trial.suggest_categorical("pool", list(pu.POOLS))],
            "mlp_units": 3 * [pu.MLPS[trial.suggest_categorical("mlp", list(pu.MLPS))]],
            "dropout_prob_theta": trial.suggest_float("dropout", 0.0, 0.3),
            "learning_rate": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "max_steps": trial.suggest_categorical("max_steps", [500, 1000, 2000]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
            "windows_batch_size": trial.suggest_categorical("wbs", [256, 512, 1024]),
            "scaler_type": trial.suggest_categorical("scaler", ["robust", "standard"]),
            "futr_exog_list": futr, "hist_exog_list": hist or None,
            "val_check_steps": 50, "early_stop_patience_steps": 5, "random_seed": 42,
        }
    return config


def run_tune():
    futr, hist = VARIANTS[FINAL_VARIANT]
    auto = AutoNHITS(h=pu.H, loss=MAE(), valid_loss=MAE(),
                     config=nhits_space(futr, hist),
                     search_alg=optuna.samplers.TPESampler(seed=42),
                     backend="optuna", num_samples=N_TRIALS)
    nf = NeuralForecast(models=[auto], freq=1)
    t0 = time.time()
    train = data.loc[data["ts"] <= TUNE_CUTOFF,
                     ["unique_id", "ds", "y"] + futr + hist]
    nf.fit(df=train, val_size=30 * 24)
    print(f"AutoNHITS: {N_TRIALS} проб, {time.time() - t0:.0f} с")

    study = nf.models[0].results
    study.trials_dataframe().to_csv(
        pu.OUT / "trials_mae.csv", index=False, encoding="utf-8-sig")
    best = study.best_trial.params
    json.dump(best, open(pu.BEST_FILE, "w", encoding="utf-8"), indent=2)
    print(f"Лучшие (MAE): {best}\nСохранено: {pu.BEST_FILE}")

    _, m = eval_on_val(nf, futr, hist)
    print(f"VAL: MAE {m['MAE_MW']:.1f}, top1 {m['CSM_hit_pct']:.0f}%, "
          f"top1/2 {m['CSM_hit_top2_pct']:.0f}%, ±1 {m['CSM_pm1_pct']:.0f}%, "
          f"дней {m['CSM_days']}")


# ── MODE = tune_csm (Optuna по CSM top2 + λ_ramp) ────────────────
def run_tune_csm():
    futr, hist = VARIANTS[FINAL_VARIANT]
    std = data.loc[data["ts"] <= TUNE_CUTOFF, "y"].std()

    def make_loss(lam):
        return HybridCSMPhysicsLoss(
            ramp_limit_mw=RAMP_LIMIT_MW / std, lambda_ramp=lam,
            lambda_cap=0.0, capacity_mw=None,
        )

    def objective(trial):
        p = {
            "input_size": trial.suggest_categorical("input_size", [72, 120, 168]),
            "freq": trial.suggest_categorical("freq", list(pu.FREQS)),
            "pool": trial.suggest_categorical("pool", list(pu.POOLS)),
            "mlp":  trial.suggest_categorical("mlp", list(pu.MLPS)),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "lr": trial.suggest_float("lr", 2e-4, 2e-3, log=True),
            "max_steps": trial.suggest_categorical("max_steps", [500, 1000, 1500]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "wbs": trial.suggest_categorical("wbs", [512, 1024]),
            "scaler": "standard",
            "lambda_ramp": trial.suggest_float("lambda_ramp", 0.05, 2.0, log=True),
        }
        kw = dict(
            input_size=p["input_size"],
            n_freq_downsample=pu.FREQS[p["freq"]],
            n_pool_kernel_size=pu.POOLS[p["pool"]],
            mlp_units=3 * [pu.MLPS[p["mlp"]]],
            dropout_prob_theta=p["dropout"], learning_rate=p["lr"],
            max_steps=p["max_steps"], batch_size=p["batch_size"],
            windows_batch_size=p["wbs"], scaler_type=p["scaler"],
            val_check_steps=50, early_stop_patience_steps=5,
        )
        nf = fit_model(futr, hist, make_loss(p["lambda_ramp"]), kw, seeds=(42,))
        _, m = eval_on_val(nf, futr, hist)
        for k in ("MAE_MW", "CSM_hit_pct", "CSM_hit_top2_pct",
                  "CSM_pm1_pct", "bias_MW", "CSM_days"):
            trial.set_user_attr(k, float(m[k]))
        print(f"[{trial.number}] top1 {m['CSM_hit_pct']:.0f}%, "
              f"top1/2 {m['CSM_hit_top2_pct']:.0f}%, ±1 {m['CSM_pm1_pct']:.0f}%, "
              f"MAE {m['MAE_MW']:.1f}, λ={p['lambda_ramp']:.2f}")
        del nf
        torch.cuda.empty_cache()
        return m["CSM_hit_top2_pct"] + 0.3 * m["CSM_pm1_pct"] - 0.1 * m["MAE_MW"]

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.enqueue_trial({
        "input_size": 168, "freq": "4-2-1", "pool": "8-4-1", "mlp": "512x2",
        "dropout": 0.24, "lr": 5e-4, "max_steps": 1500, "batch_size": 32,
        "wbs": 1024, "lambda_ramp": 0.5,
    })
    study.optimize(objective, n_trials=N_TRIALS,
                   callbacks=[lambda s, t: s.trials_dataframe().to_csv(
                       pu.OUT / "trials_csm.csv", index=False, encoding="utf-8-sig")])
    best = {**study.best_trial.params, "scaler": "standard"}
    json.dump(best, open(pu.BEST_FILE, "w", encoding="utf-8"), indent=2)
    print(f"\nЛучшие (CSM top2): {best}\nattrs={study.best_trial.user_attrs}")
    print(f"Сохранено: {pu.BEST_FILE}")


# ── MODE = compare (loss modes) ──────────────────────────────────
def run_compare():
    futr, hist = VARIANTS[FINAL_VARIANT]
    runs = {
        "hybrid_default": physics_loss,
        "hybrid_strong_rank": HybridCSMPhysicsLoss(
            ramp_limit_mw=RAMP_LIMIT_MW, capacity_mw=CAPACITY_MW,
            scale_mw=physics_loss.scale_mw,
            lambda_ramp=0.03, lambda_cap=0.02,
            lambda_rank=0.5, lambda_peak=0.25,
            tau_mw=physics_loss.tau_mw, win_len=6),
        "peak": PeakAwareLoss(lambda_shape=0.5, lambda_peak=0.2,
                              tau=0.25, lags=(1, 2, 3, 6)),
    }
    rows = []
    for name, loss in runs.items():
        print(f"\n=== {name} ===")
        nf = fit_model(futr, hist, loss, default_nhits_kw(), seeds=(42, 7, 123))
        _, m = eval_on_val(nf, futr, hist)
        m = {**m, "run": name}
        rows.append(m)
        print(f"{name}: top1 {m['CSM_hit_pct']:.1f}%, top1/2 {m['CSM_hit_top2_pct']:.1f}%, "
              f"±1 {m['CSM_pm1_pct']:.1f}%, MAE {m['MAE_MW']:.1f}")
        del nf
        torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(pu.OUT / "compare_loss.csv",
                              index=False, encoding="utf-8-sig")


# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    register_loss(HybridCSMPhysicsLoss)
    if MODE == "select":
        run_select()
    elif MODE == "tune":
        run_tune()
    elif MODE == "tune_csm":
        run_tune_csm()
    elif MODE == "compare":
        run_compare()
    else:
        raise ValueError(f"MODE={MODE!r}")