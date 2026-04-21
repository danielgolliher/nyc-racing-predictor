"""Pull NYC Open Data + NOAA weather into local parquet files.

Data sources:
  - 311 Noise-Vehicle + Noise-Street/Sidewalk complaints (erm2-nwe9)
  - NYPD Motor Vehicle Collisions (h9gi-nx95)
  - NOAA GHCN daily weather (Central Park)

Speed-camera violation data dropped — the public dataset (hekt-pqw7) is the
parking-tickets corpus with corrupted date fields and no lat/lng. 311 +
collisions both carry lat/lng and cover the signals we need.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (
    DATA_DIR,
    HISTORY_START,
    SOCRATA_DOMAIN,
    DATASETS,
    USER_AGENT,
)

SOCRATA_BASE = f"https://{SOCRATA_DOMAIN}/resource"
PAGE = 50_000


def socrata_pull(dataset_id: str, where: str, select: str | None = None) -> pd.DataFrame:
    """Paginated Socrata pull. Returns a single DataFrame."""
    rows: list[dict] = []
    offset = 0
    url = f"{SOCRATA_BASE}/{dataset_id}.json"
    while True:
        params = {
            "$where": where,
            "$limit": PAGE,
            "$offset": offset,
            "$order": ":id",
        }
        if select:
            params["$select"] = select
        r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
        r.raise_for_status()
        chunk = r.json()
        if not chunk:
            break
        rows.extend(chunk)
        print(f"  {dataset_id}: {len(rows):,} rows (offset {offset:,})")
        if len(chunk) < PAGE:
            break
        offset += PAGE
        time.sleep(0.25)
    return pd.DataFrame(rows)


def pull_311() -> None:
    """Pull vehicle-adjacent 311 complaints since HISTORY_START."""
    since = HISTORY_START.isoformat()
    # Broad net: any Noise-Vehicle plus street-sidewalk noise (racing crowds, loud music)
    # plus Illegal Parking (block parties, street takeovers clog the block).
    where = (
        f"created_date >= '{since}T00:00:00' "
        f"AND latitude IS NOT NULL "
        f"AND ("
        f"  complaint_type = 'Noise - Vehicle' "
        f"  OR (complaint_type = 'Noise - Street/Sidewalk' AND descriptor IN ('Loud Music/Party','Loud Talking'))"
        f"  OR (complaint_type = 'Illegal Parking' AND descriptor LIKE '%Blocked%')"
        f")"
    )
    select = (
        "unique_key, created_date, complaint_type, descriptor, "
        "borough, incident_zip, police_precinct, council_district, "
        "latitude, longitude"
    )
    print("Pulling 311 complaints...")
    df = socrata_pull(DATASETS["sr_311"], where, select)
    df["created_date"] = pd.to_datetime(df["created_date"])
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])
    out = DATA_DIR / "sr_311.parquet"
    df.to_parquet(out, index=False)
    print(f"  wrote {out} ({len(df):,} rows)")


def pull_collisions() -> None:
    """Pull NYPD collisions with racing-adjacent contributing factors or late-night."""
    since = HISTORY_START.isoformat()
    factors = [
        "Unsafe Speed",
        "Aggressive Driving/Road Rage",
        "Following Too Closely",
        "Drugs (Illegal)",
        "Alcohol Involvement",
        "Reaction to Uninvolved Vehicle",
        "Passing or Lane Usage Improper",
        "Driverless/Runaway Vehicle",
    ]
    factor_list = ",".join(f"'{f}'" for f in factors)
    where = (
        f"crash_date >= '{since}T00:00:00' "
        f"AND latitude IS NOT NULL "
        f"AND contributing_factor_vehicle_1 IN ({factor_list})"
    )
    select = (
        "collision_id, crash_date, crash_time, borough, zip_code, "
        "latitude, longitude, on_street_name, off_street_name, "
        "number_of_persons_injured, number_of_persons_killed, "
        "number_of_pedestrians_injured, number_of_pedestrians_killed, "
        "contributing_factor_vehicle_1, contributing_factor_vehicle_2, "
        "vehicle_type_code1, vehicle_type_code2"
    )
    print("Pulling collisions (reckless-driving factors)...")
    df = socrata_pull(DATASETS["collisions"], where, select)
    df["crash_date"] = pd.to_datetime(df["crash_date"]).dt.date
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude"])
    # Drop obviously bad coords (NYC is ~40.5-40.92 N, -74.25 to -73.7 W)
    df = df[(df.latitude.between(40.4, 41.0)) & (df.longitude.between(-74.3, -73.6))]

    def parse_crash_ts(row):
        t = row["crash_time"]
        if not isinstance(t, str) or ":" not in t:
            return pd.NaT
        try:
            h, m = t.split(":")
            return pd.Timestamp(row["crash_date"]) + pd.Timedelta(hours=int(h), minutes=int(m))
        except (ValueError, TypeError):
            return pd.NaT

    df["crash_ts"] = df.apply(parse_crash_ts, axis=1)
    out = DATA_DIR / "collisions.parquet"
    df.to_parquet(out, index=False)
    print(f"  wrote {out} ({len(df):,} rows)")


def pull_weather() -> None:
    """NOAA GHCN daily data for Central Park (station USW00094728)."""
    # No token needed for NCEI Access Data Service
    start = HISTORY_START.isoformat()
    end = "2026-04-21"
    url = (
        "https://www.ncei.noaa.gov/access/services/data/v1"
        "?dataset=daily-summaries"
        f"&stations=USW00094728"
        f"&startDate={start}"
        f"&endDate={end}"
        "&dataTypes=TMAX,TMIN,PRCP,AWND"
        "&format=json"
        "&units=standard"
    )
    print("Pulling NOAA weather (Central Park)...")
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        print("  NOAA returned no rows — check date range")
        return
    df["DATE"] = pd.to_datetime(df["DATE"]).dt.date
    for col in ("TMAX", "TMIN", "PRCP", "AWND"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    out = DATA_DIR / "weather.parquet"
    df.to_parquet(out, index=False)
    print(f"  wrote {out} ({len(df):,} rows)")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "311"):
        pull_311()
    if which in ("all", "collisions"):
        pull_collisions()
    if which in ("all", "weather"):
        pull_weather()
