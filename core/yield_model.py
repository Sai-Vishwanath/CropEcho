"""Runtime inference helper for CropEcho Model 5 (regional APY yield ML).

Lazy-loads models/yield_model_bundle.joblib (never loads on import) and falls
back gracefully when the artifact is absent. Provides state-level baseline
estimates from DES APY 1997-2023, not field-sensor-verified yield forecasts.
"""
import math
from pathlib import Path

import pandas as pd

_BUNDLE_V2_PATH = Path(__file__).resolve().parents[1] / "models" / "yield_model_bundle_v2.joblib"
_BUNDLE_PATH = Path(__file__).resolve().parents[1] / "models" / "yield_model_bundle.joblib"
_BUNDLE_CACHE = None
_BUNDLE_TRIED = False

# Approximate centroids for major Indian agricultural states present in APY data
_STATE_CENTROIDS = [
    ("Andhra Pradesh", 15.9, 79.7),
    ("Assam", 26.2, 92.9),
    ("Bihar", 25.1, 85.3),
    ("Chhattisgarh", 21.3, 81.9),
    ("Gujarat", 22.3, 71.2),
    ("Haryana", 29.1, 76.1),
    ("Himachal Pradesh", 31.1, 77.2),
    ("Jharkhand", 23.6, 85.3),
    ("Karnataka", 15.3, 75.7),
    ("Kerala", 10.9, 76.3),
    ("Madhya Pradesh", 23.3, 77.4),
    ("Maharashtra", 19.8, 75.7),
    ("Maharashtra", 21.15, 79.09),  # Vidarbha / Nagpur anchor
    ("Odisha", 20.9, 85.1),
    ("Punjab", 31.1, 75.3),
    ("Rajasthan", 27.0, 74.2),
    ("Tamil Nadu", 11.1, 78.7),
    ("Telangana", 18.1, 79.0),
    ("Uttar Pradesh", 26.8, 80.9),
    ("Uttarakhand", 30.1, 79.0),
    ("West Bengal", 22.9, 87.9),
]


def nearest_indian_state(lat, lon):
    """Map (lat, lon) inside India to the closest major agricultural state name."""
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat_f) and math.isfinite(lon_f)):
        return None
    # Rough bounding box for India
    if not (6.0 <= lat_f <= 37.5 and 68.0 <= lon_f <= 97.5):
        return None
    best_state = None
    best_dist = float("inf")
    for state, slat, slon in _STATE_CENTROIDS:
        dist = (lat_f - slat) ** 2 + (lon_f - slon) ** 2
        if dist < best_dist:
            best_dist = dist
            best_state = state
    return best_state


def load_yield_bundle(bundle_path=None):
    """Load the trained yield model bundle lazily; return None if missing."""
    global _BUNDLE_CACHE, _BUNDLE_TRIED
    if bundle_path is not None:
        path = Path(bundle_path)
        if not path.exists():
            return None
        import joblib
        return joblib.load(path)
    if _BUNDLE_TRIED:
        return _BUNDLE_CACHE
    _BUNDLE_TRIED = True
    chosen = _BUNDLE_V2_PATH if _BUNDLE_V2_PATH.exists() else _BUNDLE_PATH
    if not chosen.exists():
        _BUNDLE_CACHE = None
        return None
    try:
        import joblib
        _BUNDLE_CACHE = joblib.load(chosen)
    except Exception:
        _BUNDLE_CACHE = None
    return _BUNDLE_CACHE


def predict_regional_yield(crop_type, lat, lon, bundle=None):
    """Return dict with regional ML yield baseline (tonnes/ha), or None if unavailable."""
    active_bundle = bundle if bundle is not None else load_yield_bundle()
    if not active_bundle or crop_type not in active_bundle.get("models", {}):
        return None

    model = active_bundle["models"][crop_type]
    state_map = active_bundle.get("state_lookups", {}).get(crop_type, {})
    nat = active_bundle.get("national_lookups", {}).get(crop_type)
    if not nat:
        return None

    matched_state = nearest_indian_state(lat, lon)
    if matched_state and matched_state in state_map:
        ref = state_map[matched_state]
        scope = matched_state
    else:
        ref = nat
        scope = "All-India Avg"
        matched_state = "Unknown"

    row_data = {
        "year_num": int(nat["latest_year"]) + 1,
        "log_area": math.log1p(float(ref["median_area"])),
        "lag1_yield": float(ref["lag1_yield"]),
        "lag2_yield": float(ref["lag2_yield"]),
        "district_hist_mean": float(ref["hist_mean"]),
        "state_hist_mean": float(ref["hist_mean"]),
        "state_name": matched_state,
        "season": ref["season"],
    }
    weather_cols = active_bundle.get("weather_features", [])
    for col in weather_cols:
        row_data[col] = float(ref.get(col, nat.get(col, 0.0)))
    row = pd.DataFrame([row_data])

    cap = float(active_bundle.get("caps_t_ha", {}).get(crop_type, 12.0))
    raw_pred = float(model.predict(row)[0])
    if not math.isfinite(raw_pred):
        return None
    pred = round(max(0.05, min(cap, raw_pred)), 2)
    source_label = (
        "ML Regional Baseline (DES APY + NASA POWER 1997-2023)"
        if weather_cols
        else "ML Regional Baseline (DES APY 1997-2023)"
    )
    return {
        "yield_t_ha": pred,
        "state_scope": scope,
        "season": ref["season"],
        "source": source_label,
    }
