"""Fetch NASA POWER Agroclimatology daily weather (1997-2023) for Indian states.

Zero API key required (open NASA Earthdata/POWER API). Aggregates daily
temperature, max temp, bias-corrected rainfall, solar radiation, and relative
humidity into crop-season features saved to:
  datasets/weather_nasa_power/state_seasonal_weather.csv
"""
import csv
import json
import time
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "datasets" / "weather_nasa_power"
OUT_CSV = OUT_DIR / "state_seasonal_weather.csv"

# Approximate geographic centroids for all 34 states/UTs in DES APY crop-seasons.csv
STATE_CENTROIDS = {
    "Andhra Pradesh": (15.9, 79.7),
    "Arunachal Pradesh": (28.2, 94.7),
    "Assam": (26.2, 92.9),
    "Bihar": (25.1, 85.3),
    "Chandigarh": (30.7, 76.8),
    "Chhattisgarh": (21.3, 81.9),
    "Goa": (15.3, 74.1),
    "Gujarat": (22.3, 71.2),
    "Haryana": (29.1, 76.1),
    "Himachal Pradesh": (31.1, 77.2),
    "Jammu And Kashmir": (33.8, 75.3),
    "Jharkhand": (23.6, 85.3),
    "Karnataka": (15.3, 75.7),
    "Kerala": (10.9, 76.3),
    "Ladakh": (34.2, 77.6),
    "Madhya Pradesh": (23.3, 77.4),
    "Maharashtra": (19.8, 75.7),
    "Manipur": (24.7, 93.9),
    "Meghalaya": (25.5, 91.4),
    "Mizoram": (23.2, 92.9),
    "Nagaland": (26.2, 94.6),
    "Odisha": (20.9, 85.1),
    "Puducherry": (11.9, 79.8),
    "Punjab": (31.1, 75.3),
    "Rajasthan": (27.0, 74.2),
    "Sikkim": (27.5, 88.5),
    "Tamil Nadu": (11.1, 78.7),
    "Telangana": (18.1, 79.0),
    "The Dadra And Nagar Haveli And Daman And Diu": (20.4, 72.9),
    "Tripura": (23.9, 91.9),
    "Uttar Pradesh": (26.8, 80.9),
    "Uttarakhand": (30.1, 79.0),
    "West Bengal": (22.9, 87.9),
    "Andaman And Nicobar Islands": (11.7, 92.7),
}

PARAMS = "T2M,T2M_MAX,PRECTOTCORR,ALLSKY_SFC_SW_DWN,RH2M"
START_DATE = "19970101"
END_DATE = "20230630"


def fetch_state_daily(lat: float, lon: float, retries: int = 3) -> dict:
    url = (
        f"https://power.larc.nasa.gov/api/temporal/daily/point"
        f"?parameters={PARAMS}&community=AG&longitude={lon}&latitude={lat}"
        f"&start={START_DATE}&end={END_DATE}&format=JSON"
    )
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CropEcho-YieldML/2.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["properties"]["parameter"]
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"NASA POWER fetch failed after {retries} attempts: {last_err}")


def _valid(val):
    return val is not None and val > -900.0


def aggregate_seasons(state_name: str, param_dict: dict) -> list[dict]:
    # Collect daily tuples keyed by (crop_year_num, season)
    buckets = defaultdict(list)
    dates = sorted(param_dict["T2M"].keys())

    for d_str in dates:
        yr = int(d_str[:4])
        mo = int(d_str[4:6])
        tmean = param_dict["T2M"].get(d_str)
        tmax = param_dict["T2M_MAX"].get(d_str)
        rain = param_dict["PRECTOTCORR"].get(d_str)
        solar = param_dict["ALLSKY_SFC_SW_DWN"].get(d_str)
        rh = param_dict["RH2M"].get(d_str)
        if not (_valid(tmean) and _valid(tmax) and _valid(rain)):
            continue
        rec = (
            float(tmean),
            float(tmax),
            max(0.0, float(rain)),
            float(solar) if _valid(solar) else None,
            float(rh) if _valid(rh) else None,
        )

        # Agricultural year mapping aligned with DES APY `year` (start_year = yr for Jun-Dec)
        if mo in (6, 7, 8, 9, 10):
            buckets[(yr, "Kharif")].append(rec)
        if mo in (8, 9, 10, 11):
            buckets[(yr, "Autumn")].append(rec)
        if mo in (11, 12):
            buckets[(yr, "Rabi")].append(rec)
            buckets[(yr, "Winter")].append(rec)
        elif mo in (1, 2, 3):
            buckets[(yr - 1, "Rabi")].append(rec)
            if mo in (1, 2):
                buckets[(yr - 1, "Winter")].append(rec)
        if mo in (3, 4, 5, 6):
            buckets[(yr - 1, "Summer")].append(rec)
        # Whole Year: Jun(yr) .. May(yr+1)
        ay = yr if mo >= 6 else yr - 1
        buckets[(ay, "Whole Year")].append(rec)

    rows = []
    for (year_num, season), recs in sorted(buckets.items()):
        if not (1997 <= year_num <= 2022) or len(recs) < 40:
            continue
        tmeans = [r[0] for r in recs]
        tmaxs = [r[1] for r in recs]
        rains = [r[2] for r in recs]
        solars = [r[3] for r in recs if r[3] is not None]
        rhs = [r[4] for r in recs if r[4] is not None]
        rows.append({
            "state_name": state_name,
            "year_num": year_num,
            "season": season,
            "season_rain_mm": round(sum(rains), 2),
            "season_tmean_c": round(sum(tmeans) / len(tmeans), 2),
            "season_tmax_c": round(sum(tmaxs) / len(tmaxs), 2),
            "heat_stress_days": sum(1 for t in tmaxs if t > 35.0),
            "dry_days": sum(1 for p in rains if p < 1.0),
            "season_solar": round(sum(solars) / len(solars), 2) if solars else "",
            "season_rh_pct": round(sum(rhs) / len(rhs), 2) if rhs else "",
        })
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = []
    states = sorted(STATE_CENTROIDS.items())
    for idx, (state_name, (lat, lon)) in enumerate(states, 1):
        print(f"[{idx:02d}/{len(states)}] Fetching {state_name} ({lat}, {lon}) ...", flush=True)
        params = fetch_state_daily(lat, lon)
        s_rows = aggregate_seasons(state_name, params)
        all_rows.extend(s_rows)
        print(f"    -> {len(s_rows)} state-season-year rows", flush=True)
        time.sleep(0.25)  # Polite spacing for public NASA API

    fieldnames = [
        "state_name", "year_num", "season",
        "season_rain_mm", "season_tmean_c", "season_tmax_c",
        "heat_stress_days", "dry_days", "season_solar", "season_rh_pct",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\nDONE! Wrote {len(all_rows):,} rows -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
