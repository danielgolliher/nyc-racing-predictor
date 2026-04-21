"""Build the operational HTML map + CSV brief.

Outputs:
  output/index.html         — interactive Folium map (heatmap + tonight's top-20 pins + precinct overlay)
  output/tonight_brief.csv  — NYPD hand-off table: rank, precinct, hex, lat/lng, p
  output/methodology.md     — written by write_methodology.py (separate step)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import folium
from folium.plugins import HeatMap
import h3
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, OUTPUT_DIR, TODAY

TOP_N = 20
TOP_N_OVERALL = 60  # show more on the map for situational awareness


def hex_polygon(hx: str) -> list[list[float]]:
    ring = h3.cell_to_boundary(hx)
    return [[lat, lng] for lat, lng in ring]


def render():
    scores = pd.read_parquet(DATA_DIR / "scores_tonight.parquet")
    ctx = pd.read_parquet(DATA_DIR / "hex_context.parquet")
    events = pd.read_parquet(DATA_DIR / "events.parquet")
    metrics = json.loads((OUTPUT_DIR / "metrics.json").read_text())

    scores = scores.merge(
        ctx[["hex", "dominant_precinct", "total_night_events", "total_signal"]],
        on="hex",
        how="left",
        suffixes=("", "_y"),
    )

    # NYPD operational hand-off: top-N hexes, with a hint of geography for the desk
    brief = scores.head(TOP_N).copy()
    brief["rank"] = range(1, len(brief) + 1)
    brief["lat"] = brief["hex_lat"]
    brief["lng"] = brief["hex_lng"]
    brief["precinct"] = brief["dominant_precinct"].fillna("unknown")
    brief = brief[[
        "rank", "precinct", "hex", "lat", "lng", "p_tonight",
        "total_night_events", "total_signal",
        "hex_nights_past_30d", "hex_signal_past_30d",
    ]]
    brief.columns = [
        "rank", "precinct", "h3", "lat", "lng", "p_tonight",
        "historical_night_events", "historical_signal",
        "night_events_past_30d", "signal_past_30d",
    ]
    brief.to_csv(OUTPUT_DIR / "tonight_brief.csv", index=False)
    print(f"wrote {OUTPUT_DIR / 'tonight_brief.csv'}")

    # Build the map
    m = folium.Map(location=[40.72, -73.96], zoom_start=11, tiles="cartodbpositron")

    # Historical heat layer (all night events weighted)
    night_events = events[events["is_night"]].copy()
    heat_pts = list(zip(
        night_events["latitude"].tolist(),
        night_events["longitude"].tolist(),
        night_events["weight"].tolist(),
    ))
    HeatMap(
        heat_pts,
        name="Historical night-event density (3y)",
        radius=8,
        blur=10,
        min_opacity=0.3,
        max_zoom=14,
    ).add_to(m)

    # Top hexes for tonight as colored polygons
    top_display = scores.head(TOP_N_OVERALL)
    tonight_layer = folium.FeatureGroup(name=f"Tonight's top {TOP_N_OVERALL} hexes")

    for i, row in top_display.reset_index(drop=True).iterrows():
        poly = hex_polygon(row["hex"])
        rank = i + 1
        is_top20 = rank <= TOP_N
        color = "#d90429" if is_top20 else "#f77f00"
        opacity = 0.75 if is_top20 else 0.4
        tooltip = (
            f"<b>Rank #{rank}</b> (P={row['p_tonight']:.2f})<br>"
            f"Precinct: {row.get('dominant_precinct', 'unknown')}<br>"
            f"Historical events (3y): {int(row.get('total_night_events', 0))}<br>"
            f"Past 30d: {int(row.get('hex_nights_past_30d', 0))} events<br>"
            f"<code>{row['hex']}</code>"
        )
        folium.Polygon(
            locations=poly,
            color=color,
            weight=2,
            fill=True,
            fill_opacity=opacity,
            tooltip=folium.Tooltip(tooltip),
        ).add_to(tonight_layer)
    tonight_layer.add_to(m)

    # Top-20 numbered pins for the dispatcher
    pin_layer = folium.FeatureGroup(name=f"Top {TOP_N} dispatch priorities")
    for i, row in brief.iterrows():
        folium.Marker(
            location=[row["lat"], row["lng"]],
            icon=folium.DivIcon(
                html=(
                    f'<div style="background:#d90429;color:white;border-radius:50%;'
                    f'width:26px;height:26px;line-height:26px;text-align:center;'
                    f'font-weight:bold;border:2px solid white;">{int(row["rank"])}</div>'
                )
            ),
            tooltip=(
                f"#{int(row['rank'])} · P={row['p_tonight']:.2f} · "
                f"Precinct {row['precinct']} · {row['h3']}"
            ),
        ).add_to(pin_layer)
    pin_layer.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)

    # Header block
    tonight_date = pd.Timestamp(TODAY).strftime("%A, %B %-d %Y")
    header_html = f"""
    <div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
                background:white;padding:10px 18px;border-radius:8px;
                box-shadow:0 2px 8px rgba(0,0,0,0.2);z-index:9999;
                font-family:-apple-system,system-ui,sans-serif;max-width:720px;">
      <div style="font-size:15px;font-weight:700;">NYC Drag-Racing Signal Predictor</div>
      <div style="font-size:12px;color:#444;margin-top:2px;">
        Forecast for the night of <b>{tonight_date}</b> (22:00–04:59).
        Red hexes = top {TOP_N} dispatch priorities.
        Orange = top {TOP_N_OVERALL}.
        Heatmap = 3-year historical night-event density.
      </div>
      <div style="font-size:11px;color:#777;margin-top:4px;">
        Holdout ROC-AUC {metrics['roc_auc']:.3f} ·
        PR-AUC {metrics['avg_precision']:.3f} ·
        Precision@Top-20/night {metrics['precision_at_top20_per_night']:.2f}
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(header_html))

    out = OUTPUT_DIR / "index.html"
    m.save(str(out))
    print(f"wrote {out}")


if __name__ == "__main__":
    render()
