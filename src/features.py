"""Feature engineering for the racing predictor.

Converts raw 311 + collisions into a per-(hex, night) event table, plus
hex-level context features the model can condition on.

The unit of prediction is (hex, date-night) where a date-night spans
22:00 on date → 04:00 the next morning. We bundle the wee hours with
the preceding Friday/Saturday night because that's how street racers
(and NYPD patrol shifts) think about it.
"""
from __future__ import annotations

import sys
from pathlib import Path
from datetime import timedelta

import h3
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, H3_RES, NIGHT_HOURS

SIGNAL_WEIGHTS = {
    "311_noise_vehicle": 1.0,
    "311_noise_street": 0.6,
    "311_illegal_parking": 0.4,
    "collision_reckless": 2.0,
    "collision_reckless_pedhit": 3.5,
    "collision_reckless_fatal": 5.0,
}


def classify_311(row) -> str:
    ct = row["complaint_type"]
    if ct == "Noise - Vehicle":
        return "311_noise_vehicle"
    if ct == "Noise - Street/Sidewalk":
        return "311_noise_street"
    return "311_illegal_parking"


def classify_collision(row) -> str:
    if row.get("number_of_persons_killed", 0) and int(row["number_of_persons_killed"]) > 0:
        return "collision_reckless_fatal"
    if row.get("number_of_pedestrians_injured", 0) and int(row["number_of_pedestrians_injured"]) > 0:
        return "collision_reckless_pedhit"
    return "collision_reckless"


def assign_night_date(ts: pd.Timestamp) -> pd.Timestamp:
    """Attribute early-morning hours (00:00-04:59) to the previous calendar date."""
    if ts.hour < 5:
        return (ts - timedelta(days=1)).normalize()
    return ts.normalize()


def build_events() -> pd.DataFrame:
    """Unify 311 + collisions into a single event table keyed by hex + night."""
    sr = pd.read_parquet(DATA_DIR / "sr_311.parquet")
    coll = pd.read_parquet(DATA_DIR / "collisions.parquet")

    sr = sr.rename(columns={"created_date": "ts"})
    sr["category"] = sr.apply(classify_311, axis=1)
    sr["event_id"] = "311_" + sr["unique_key"].astype(str)
    sr["source"] = "311"
    sr["precinct"] = sr["police_precinct"].str.extract(r"(\d+)").astype(float)

    coll = coll.rename(columns={"crash_ts": "ts"})
    coll["category"] = coll.apply(classify_collision, axis=1)
    coll["event_id"] = "coll_" + coll["collision_id"].astype(str)
    coll["source"] = "collision"
    coll["precinct"] = np.nan  # collisions dataset doesn't carry precinct

    cols = ["event_id", "source", "ts", "category", "latitude", "longitude",
            "borough", "precinct"]
    events = pd.concat([sr[cols], coll[cols]], ignore_index=True)
    events = events.dropna(subset=["ts", "latitude", "longitude"])
    events["ts"] = pd.to_datetime(events["ts"])

    events["hour"] = events["ts"].dt.hour
    events["is_night"] = events["hour"].isin(NIGHT_HOURS)
    events["night_date"] = events["ts"].apply(assign_night_date)
    events["dow"] = events["night_date"].dt.dayofweek  # 0=Mon .. 6=Sun
    events["month"] = events["night_date"].dt.month
    events["is_weekend_night"] = events["dow"].isin([4, 5])  # Fri/Sat nights

    events["hex"] = [
        h3.latlng_to_cell(lat, lng, H3_RES)
        for lat, lng in zip(events["latitude"], events["longitude"])
    ]
    events["weight"] = events["category"].map(SIGNAL_WEIGHTS).fillna(0.5)

    out = DATA_DIR / "events.parquet"
    events.to_parquet(out, index=False)
    print(f"wrote {out} ({len(events):,} events)")
    return events


def build_hex_night_panel(events: pd.DataFrame) -> pd.DataFrame:
    """Wide panel: one row per (hex, night_date) with aggregate signals.

    Only nights where we observed at least one event in the hex. For
    modeling we'll generate a balanced negative sample per hex so the
    classifier sees 'quiet nights' too.
    """
    night = events[events["is_night"]].copy()
    agg = (
        night.groupby(["hex", "night_date"], observed=True)
        .agg(
            n_events=("event_id", "count"),
            signal=("weight", "sum"),
            n_311=("source", lambda s: (s == "311").sum()),
            n_coll=("source", lambda s: (s == "collision").sum()),
        )
        .reset_index()
    )
    agg["dow"] = agg["night_date"].dt.dayofweek
    agg["month"] = agg["night_date"].dt.month
    agg["is_weekend_night"] = agg["dow"].isin([4, 5])
    out = DATA_DIR / "hex_night_panel.parquet"
    agg.to_parquet(out, index=False)
    print(f"wrote {out} ({len(agg):,} hex-nights)")
    return agg


def build_hex_context(events: pd.DataFrame) -> pd.DataFrame:
    """Per-hex features that don't depend on the specific night."""
    night = events[events["is_night"]]
    ctx = (
        night.groupby("hex", observed=True)
        .agg(
            total_night_events=("event_id", "count"),
            total_signal=("weight", "sum"),
            n_fatal=("category", lambda s: (s == "collision_reckless_fatal").sum()),
            n_pedhit=("category", lambda s: (s == "collision_reckless_pedhit").sum()),
            first_seen=("night_date", "min"),
            last_seen=("night_date", "max"),
        )
        .reset_index()
    )
    # approx center lat/lng per hex
    centers = [h3.cell_to_latlng(h) for h in ctx["hex"]]
    ctx["lat"] = [c[0] for c in centers]
    ctx["lng"] = [c[1] for c in centers]

    # most-frequent precinct per hex (from 311 rows that carry precinct)
    sr_only = events[(events["source"] == "311") & events["precinct"].notna()]
    prec = (
        sr_only.groupby("hex", observed=True)["precinct"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
        .reset_index()
        .rename(columns={"precinct": "dominant_precinct"})
    )
    ctx = ctx.merge(prec, on="hex", how="left")

    out = DATA_DIR / "hex_context.parquet"
    ctx.to_parquet(out, index=False)
    print(f"wrote {out} ({len(ctx):,} hexes)")
    return ctx


if __name__ == "__main__":
    events = build_events()
    build_hex_night_panel(events)
    build_hex_context(events)
