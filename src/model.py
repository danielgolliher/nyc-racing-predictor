"""Train a night-level racing-signal predictor.

Target: P(signal event in this hex tonight | hex context, weather, calendar).
Unit of prediction: (hex, night_date).

Positive rows come from `hex_night_panel.parquet` (hex-nights where at least
one signal event fired). We generate balanced negatives by sampling quiet
nights for hexes that have *ever* had a signal event — focusing the model
on "which of our known-hot hexes are hot tonight?" rather than learning to
reject zero-signal hexes citywide.

Evaluation: temporal holdout of the last HOLDOUT_DAYS days. Report
precision@top-N-per-night, calibration, and feature importance.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

HAVE_LGBM = False
try:
    import lightgbm as lgb  # noqa: F401
    HAVE_LGBM = True
except (ImportError, OSError):
    pass
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, OUTPUT_DIR, TODAY, HOLDOUT_DAYS, HISTORY_START


FEATURE_COLS = [
    # hex context
    "hex_total_night_events",
    "hex_total_signal",
    "hex_n_fatal",
    "hex_n_pedhit",
    "hex_lat",
    "hex_lng",
    # calendar
    "dow",
    "month",
    "is_weekend_night",
    "is_holiday_adjacent",
    # weather
    "tmax",
    "tmin",
    "prcp",
    "is_dry",
    "is_warm",
    # rolling hex history (leakage-safe: all prior to night_date)
    "hex_nights_past_30d",
    "hex_nights_past_90d",
    "hex_signal_past_30d",
]


def load_weather() -> pd.DataFrame:
    w = pd.read_parquet(DATA_DIR / "weather.parquet")
    w = w.rename(columns={"DATE": "night_date"})
    w["night_date"] = pd.to_datetime(w["night_date"])
    for c in ("TMAX", "TMIN", "PRCP"):
        if c not in w.columns:
            w[c] = np.nan
    w = w.rename(columns={"TMAX": "tmax", "TMIN": "tmin", "PRCP": "prcp"})
    w["is_dry"] = (w["prcp"].fillna(0) < 0.01).astype(int)
    w["is_warm"] = (w["tmax"].fillna(0) >= 65).astype(int)
    return w[["night_date", "tmax", "tmin", "prcp", "is_dry", "is_warm"]]


def build_training_frame() -> pd.DataFrame:
    """Assemble positives + sampled negatives (vectorized)."""
    panel = pd.read_parquet(DATA_DIR / "hex_night_panel.parquet")
    ctx = pd.read_parquet(DATA_DIR / "hex_context.parquet")
    panel["night_date"] = pd.to_datetime(panel["night_date"])

    pos = panel.copy()
    pos["y"] = 1

    # Vectorized negative sampling: per hex, draw 2x its positives from quiet nights.
    rng = np.random.default_rng(20260421)
    all_nights = pd.date_range(HISTORY_START, TODAY, freq="D")
    night_idx = {d: i for i, d in enumerate(all_nights)}
    n_nights = len(all_nights)

    # Map hex -> set of positive-night indices
    pos_idx = panel.assign(
        idx=panel["night_date"].map(night_idx).astype("Int64")
    ).dropna(subset=["idx"])
    pos_by_hex = pos_idx.groupby("hex")["idx"].apply(lambda s: np.array(s, dtype=int))

    neg_rows_hex = []
    neg_rows_idx = []
    for hx, p_idx in pos_by_hex.items():
        # quiet = complement of p_idx in [0, n_nights)
        mask = np.ones(n_nights, dtype=bool)
        mask[p_idx] = False
        quiet = np.flatnonzero(mask)
        take = min(len(quiet), max(5, int(len(p_idx) * 2)))
        chosen = rng.choice(quiet, size=take, replace=False)
        neg_rows_hex.extend([hx] * take)
        neg_rows_idx.extend(chosen.tolist())

    neg = pd.DataFrame({
        "hex": neg_rows_hex,
        "night_date": all_nights[neg_rows_idx],
    })
    neg["y"] = 0
    neg["n_events"] = 0
    neg["signal"] = 0.0
    neg["n_311"] = 0
    neg["n_coll"] = 0
    neg["dow"] = neg["night_date"].dt.dayofweek
    neg["month"] = neg["night_date"].dt.month
    neg["is_weekend_night"] = neg["dow"].isin([4, 5])

    df = pd.concat([pos, neg], ignore_index=True)
    df = df.merge(ctx, on="hex", how="left", suffixes=("", "_ctx"))
    df = df.rename(
        columns={
            "total_night_events": "hex_total_night_events",
            "total_signal": "hex_total_signal",
            "n_fatal": "hex_n_fatal",
            "n_pedhit": "hex_n_pedhit",
            "lat": "hex_lat",
            "lng": "hex_lng",
        }
    )
    return df


def add_rolling_history(df: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe rolling counts per hex, strictly prior to night_date.

    Vectorized: for each hex, build a dense daily series, rolling-sum, shift 1
    so the value represents strictly-past activity.
    """
    events_seen = pd.read_parquet(DATA_DIR / "hex_night_panel.parquet")
    events_seen["night_date"] = pd.to_datetime(events_seen["night_date"])

    all_nights = pd.date_range(HISTORY_START, TODAY, freq="D")

    # Dense (hex × night) series, filled 0, then rolling per hex
    dense = (
        events_seen.set_index(["hex", "night_date"])[["n_events", "signal"]]
        .reindex(pd.MultiIndex.from_product(
            [events_seen["hex"].unique(), all_nights],
            names=["hex", "night_date"],
        ))
        .fillna(0)
        .reset_index()
    )
    dense = dense.sort_values(["hex", "night_date"])

    # rolling by hex, then shift 1 to exclude the night itself
    grp = dense.groupby("hex", sort=False)
    dense["hex_nights_past_30d"] = grp["n_events"].transform(
        lambda s: s.rolling(30, min_periods=1).sum().shift(1).fillna(0)
    )
    dense["hex_nights_past_90d"] = grp["n_events"].transform(
        lambda s: s.rolling(90, min_periods=1).sum().shift(1).fillna(0)
    )
    dense["hex_signal_past_30d"] = grp["signal"].transform(
        lambda s: s.rolling(30, min_periods=1).sum().shift(1).fillna(0)
    )

    # merge onto training df
    df = df.merge(
        dense[["hex", "night_date", "hex_nights_past_30d",
               "hex_nights_past_90d", "hex_signal_past_30d"]],
        on=["hex", "night_date"],
        how="left",
    )
    for c in ("hex_nights_past_30d", "hex_nights_past_90d", "hex_signal_past_30d"):
        df[c] = df[c].fillna(0)
    return df


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    # Holiday adjacency: rough proxy (Jul 4, Dec 31, Memorial, Labor Day weekend)
    holidays = pd.to_datetime([
        "2023-07-04", "2023-09-04", "2023-12-31", "2024-01-01",
        "2024-05-27", "2024-07-04", "2024-09-02", "2024-12-31",
        "2025-01-01", "2025-05-26", "2025-07-04", "2025-09-01", "2025-12-31",
        "2026-01-01",
    ])
    df["is_holiday_adjacent"] = df["night_date"].isin(holidays).astype(int)
    return df


def train_and_score():
    df = build_training_frame()
    df = df.merge(load_weather(), on="night_date", how="left")
    df = add_calendar(df)
    df = add_rolling_history(df)
    df = df.fillna({"tmax": df["tmax"].median(), "tmin": df["tmin"].median(),
                    "prcp": 0, "is_dry": 1, "is_warm": 0,
                    "hex_total_night_events": 0, "hex_total_signal": 0,
                    "hex_n_fatal": 0, "hex_n_pedhit": 0})

    cutoff = pd.Timestamp(TODAY) - pd.Timedelta(days=HOLDOUT_DAYS)
    train = df[df["night_date"] < cutoff]
    test = df[df["night_date"] >= cutoff]
    print(f"train: {len(train):,}  test: {len(test):,}")

    X_tr, y_tr = train[FEATURE_COLS], train["y"]
    X_te, y_te = test[FEATURE_COLS], test["y"]

    if HAVE_LGBM:
        model = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=-1,
            num_leaves=63, min_child_samples=20, subsample=0.9,
            colsample_bytree=0.9, random_state=20260421, verbose=-1,
        )
    else:
        model = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, max_depth=None,
            max_leaf_nodes=63, min_samples_leaf=20,
            random_state=20260421,
        )
    model.fit(X_tr, y_tr)

    test = test.assign(p=model.predict_proba(X_te)[:, 1])
    auc = roc_auc_score(y_te, test["p"])
    ap = average_precision_score(y_te, test["p"])
    brier = brier_score_loss(y_te, test["p"])

    # precision@20 per night
    p_at_20 = []
    for d, grp in test.groupby("night_date"):
        if len(grp) < 5:
            continue
        top = grp.nlargest(20, "p")
        if len(top):
            p_at_20.append(top["y"].mean())
    prec20 = float(np.mean(p_at_20)) if p_at_20 else float("nan")

    metrics = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "holdout_start": str(cutoff.date()),
        "roc_auc": float(auc),
        "avg_precision": float(ap),
        "brier": float(brier),
        "precision_at_top20_per_night": prec20,
        "positive_rate_train": float(y_tr.mean()),
        "positive_rate_test": float(y_te.mean()),
    }
    (OUTPUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # Feature importance (permutation — works for any sklearn-compatible model)
    # Subsample test for speed; 10K rows is plenty for a stable ranking.
    sample = test.sample(min(10000, len(test)), random_state=0)
    perm = permutation_importance(
        model, sample[FEATURE_COLS], sample["y"],
        n_repeats=3, random_state=0, n_jobs=-1,
    )
    imp = pd.DataFrame({
        "feature": FEATURE_COLS,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False)
    imp.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    print("\nTop features (permutation importance):")
    print(imp.head(10).to_string(index=False))

    # Score *tonight* for every hex
    ctx = pd.read_parquet(DATA_DIR / "hex_context.parquet")
    weather_today = load_weather()
    tonight = pd.Timestamp(TODAY)
    ctx["night_date"] = tonight
    ctx["dow"] = tonight.dayofweek
    ctx["month"] = tonight.month
    ctx["is_weekend_night"] = int(tonight.dayofweek in (4, 5))
    wt = weather_today[weather_today["night_date"] == tonight]
    if wt.empty:
        # fall back to last-available weather
        wt = weather_today.iloc[[-1]]
    for col in ("tmax", "tmin", "prcp", "is_dry", "is_warm"):
        ctx[col] = wt[col].values[0]
    ctx = add_calendar(ctx)
    ctx = ctx.rename(
        columns={
            "total_night_events": "hex_total_night_events",
            "total_signal": "hex_total_signal",
            "n_fatal": "hex_n_fatal",
            "n_pedhit": "hex_n_pedhit",
            "lat": "hex_lat",
            "lng": "hex_lng",
        }
    )
    # rolling history up to tonight
    hist = pd.read_parquet(DATA_DIR / "hex_night_panel.parquet")
    hist["night_date"] = pd.to_datetime(hist["night_date"])
    cutoff30 = tonight - timedelta(days=30)
    cutoff90 = tonight - timedelta(days=90)
    past30 = hist[hist["night_date"] >= cutoff30].groupby("hex").agg(
        hex_nights_past_30d=("n_events", "sum"),
        hex_signal_past_30d=("signal", "sum"),
    ).reset_index()
    past90 = hist[hist["night_date"] >= cutoff90].groupby("hex").agg(
        hex_nights_past_90d=("n_events", "sum"),
    ).reset_index()
    ctx = ctx.merge(past30, on="hex", how="left").merge(past90, on="hex", how="left")
    for c in ("hex_nights_past_30d", "hex_nights_past_90d", "hex_signal_past_30d"):
        ctx[c] = ctx[c].fillna(0)

    ctx["p_tonight"] = model.predict_proba(ctx[FEATURE_COLS])[:, 1]
    ctx = ctx.sort_values("p_tonight", ascending=False)
    ctx.to_parquet(DATA_DIR / "scores_tonight.parquet", index=False)
    print(f"scored {len(ctx):,} hexes for tonight {TODAY}")


if __name__ == "__main__":
    train_and_score()
