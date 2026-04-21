# NYC Drag-Racing Signal Predictor — Methodology & Caveats

A nightly hex-level prediction of illegal street-racing / takeover activity in NYC,
intended as a **prior** to supplement (not replace) NYPD operational intelligence.

## What the model predicts

**Unit:** one H3 resolution-10 hexagon (~65 m edge, ~roughly one city block)
× one night (22:00 on date *D* → 04:59 on *D+1*).

**Target:** probability that at least one **racing-adjacent signal event** fires in
that hex-night. "Signal event" is a proxy — not a ground-truth racing bust — defined as:

| Event source | What counts | Weight in signal score |
|---|---|---|
| 311 `Noise - Vehicle` | all descriptors | 1.0 |
| 311 `Noise - Street/Sidewalk` | Loud Music/Party, Loud Talking | 0.6 |
| 311 `Illegal Parking` | blocked-street descriptors | 0.4 |
| NYPD collision | reckless factors (see below) | 2.0 |
| NYPD collision | reckless + pedestrian struck | 3.5 |
| NYPD collision | reckless + fatal | 5.0 |

Collision "reckless factors": `Unsafe Speed`, `Aggressive Driving/Road Rage`,
`Following Too Closely`, `Drugs (Illegal)`, `Alcohol Involvement`,
`Reaction to Uninvolved Vehicle`, `Passing or Lane Usage Improper`,
`Driverless/Runaway Vehicle`.

## Data sources

| Source | Dataset | Why |
|---|---|---|
| NYC Open Data | 311 Service Requests (`erm2-nwe9`) | Geocoded complaint stream; vehicle-noise descriptors are the most direct public proxy for late-night racing noise |
| NYC Open Data | Motor Vehicle Collisions (`h9gi-nx95`) | Geocoded crashes with contributing-factor labels; balances 311's complaint-bias |
| NOAA NCEI | GHCN daily, Central Park (`USW00094728`) | Temperature, precipitation, wind; warm dry weekend nights correlate with racing |

**Deliberately excluded:**
- Automated Speed Enforcement / red-light camera violations. The public `hekt-pqw7` dataset is the parking-tickets corpus with corrupted date fields and no geocoding; the FY-specific datasets only cover historical fiscal years.
- Social-media scraping. Signal-to-noise is low, and ingestion is legally fraught.

## Model

- **Algorithm:** LightGBM gradient-boosted classifier (falls back to sklearn GBM if LightGBM is unavailable).
- **Features:** historical hex intensity (total 3y, past 30d, past 90d), calendar (day-of-week, month, weekend-night flag, holiday adjacency), weather (tmax, tmin, prcp, is_dry, is_warm), hex centroid lat/lng.
- **Training window:** 3 years ending 2026-04-21, with the **last 90 days held out** for evaluation.
- **Negative sampling:** for each hex that has *ever* fired a signal event, we sample 2× its positive nights from its quiet-night pool. This focuses the classifier on separating hot-nights from quiet-nights *within known-hot hexes* — the operationally useful question — rather than rejecting the 99.99% of hexes that never fire.

## How to read the output

- `output/index.html` — interactive map. Red hexes = top-20 dispatch priorities for tonight. Orange = top-60 for situational awareness. Heatmap layer = 3-year historical night-event density.
- `output/tonight_brief.csv` — ranked table for the duty desk: rank, precinct, H3 cell, lat/lng, P(signal), historical counts, recent trend.
- `output/metrics.json` — holdout performance: ROC-AUC, PR-AUC, Brier, precision@top-20-per-night.

## Caveats an NYPD captain should know

1. **311 reporting is biased.** Affluent, denser, and whiter neighborhoods call 311 more per actual event. Industrial blocks with few residents — which are *ideal* racing locations — may underreport by an order of magnitude. We partially correct by including collisions (which are reported by first responders, not neighbors), but the bias is not fully removed. Blocks with zero signal are not necessarily safe.

2. **The target is a proxy, not a confirmed racing event.** There is no public "confirmed drag race" dataset. A hex scoring high may reflect generic late-night vehicle disorder (blocked cars, horns, drunk-driving crashes) rather than an organized race or takeover. A thoughtful dispatcher should treat model output as a prior to combine with existing intel (informant reports, social-media surveillance, prior incident logs), not as a standalone dispatch signal.

3. **Novel hotspots appear only after they generate signal.** Because negatives are sampled from known-hot hexes, the model has no opinion about a block that has never fired in 3 years. New takeover locations will be invisible until at least a handful of events are logged. Pair this model with human scanning of chatter for emerging spots.

4. **Equity and civil-liberties review is required before operational use.** Hex-level predictions can concentrate enforcement on neighborhoods with high historical complaint density, which tracks socioeconomic lines. Before deploying, a precinct should (a) review top hexes against a map of demographic boundaries, (b) set a floor for enforcement style (noise advisory → traffic stop → arrest) that scales with *independently* confirmed severity, and (c) audit outcomes monthly.

5. **Weekend nights dominate.** Fri/Sat nights have roughly 2–4× the signal density of weekday nights. If staffing is thin, weight coverage toward the Fri/Sat peak.

6. **Weather matters.** Warm, dry nights have materially more racing signal. A 45°F rainy Tuesday in February will suppress nearly all predictions; the model should say so, and it does.

7. **The model should be retrained monthly.** Racing hotspots drift; a stale model will over-rank last summer's locations.

## Reproducibility

```
cd ~/projects/nyc-racing-predictor
source .venv/bin/activate
python src/pull_data.py all          # pull latest 3y of data
python src/features.py               # H3 assignment + aggregates
python src/model.py                  # train + score tonight
python src/render_map.py             # write output/index.html + CSV
```

All data downloads cache to `data/*.parquet`; re-runs are fast.
