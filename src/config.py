"""Shared config for the NYC racing predictor."""
from __future__ import annotations

from pathlib import Path
from datetime import date, timedelta

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "docs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

TODAY = date(2026, 4, 21)
HISTORY_START = TODAY - timedelta(days=365 * 3)
HOLDOUT_DAYS = 90

H3_RES = 10

SOCRATA_DOMAIN = "data.cityofnewyork.us"
DATASETS = {
    "sr_311": "erm2-nwe9",
    "speed_cam": "7mgd-s57p",
    "red_light": "3z4x-3kaa",
    "collisions": "h9gi-nx95",
}

VEHICLE_NOISE_DESCRIPTORS = {
    "Car/Truck Music",
    "Car/Truck Horn",
    "Engine Idling",
    "Vehicle",
    "Noise, Ice Cream Truck",
}
VEHICLE_NOISE_COMPLAINT_TYPES = {
    "Noise - Vehicle",
    "Noise - Street/Sidewalk",
    "Illegal Parking",
}

NIGHT_HOURS = set(list(range(22, 24)) + list(range(0, 5)))

USER_AGENT = "nyc-racing-predictor/0.1 (civic research)"
