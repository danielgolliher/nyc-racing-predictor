# NYC Drag-Racing Signal Predictor

Hex-level nightly prediction of illegal street-racing / takeover activity
across NYC, built as a dispatch prior for NYPD precinct operations.

## What it does

- Pulls 3 years of NYC Open Data (311 vehicle/noise complaints, NYPD motor-vehicle collisions) and daily weather from NOAA.
- Aggregates events onto an **H3 resolution-10 grid** (~65 m / single-block cells) × **nightly windows** (22:00–04:59, bundling early-morning hours with the preceding date).
- Trains a gradient-boosted classifier on a 90-day temporal holdout.
- Ranks every hex for **tonight** and produces a top-20 dispatch brief.

## Current run (2026-04-21)

| Metric | Value |
|---|---|
| Training rows | 979,410 |
| Holdout (last 90 days) | 83,196 |
| ROC-AUC | 0.683 |
| PR-AUC | 0.442 |
| **Precision @ top-20 hexes/night** | **0.67** |

Top features by permutation importance:
1. `hex_nights_past_30d` — recent 30-day momentum
2. `hex_total_signal` — long-run weighted signal in the hex
3. `hex_total_night_events` — long-run count
4. `tmax` — day's high temperature
5. `dow` — day of week
6. `is_warm` / `hex_nights_past_90d` / others

## Outputs

- `output/index.html` — interactive map (heatmap + tonight's top-60 hexes + top-20 dispatch pins)
- `output/tonight_brief.csv` — ranked table for the duty desk
- `output/metrics.json` / `output/feature_importance.csv`
- `output/methodology.md` — caveats (311 bias, proxy target, equity review, etc.)

## Pipeline

```bash
./run.sh
```

or step by step:

```bash
source .venv/bin/activate
python src/pull_data.py all       # ~5 min: 1.44M 311 + 43K collisions + 1.1K weather days
python src/features.py            # ~30 s: H3 indexing + aggregates
python src/model.py               # ~90 s: train + score 27,645 hexes
python src/render_map.py          # ~10 s: HTML + CSV
```

Data caches in `data/*.parquet`; re-runs are idempotent.

## Limitations (see `output/methodology.md` for the full list)

- 311 complaint bias penalizes industrial/low-residential blocks that are *ideal* racing locations.
- Target is a **proxy** (noise + reckless-driving collisions); no public confirmed-racing label.
- Novel hotspots are invisible until they generate a few events.
- Equity review is required before operational deployment.
