"""Pure calculation helpers for Sustainability & Smart Water Pump tracking.

Reference WUE benchmarks are approximate regional ranges informed by
Mekonnen & Hoekstra (Report 47) and ICRIER-NABARD (2018) literature cited in
docs/research/datasets_yield_and_grain.md. Always label them as approximate
reference bands, not exact site-specific requirements.
"""
from collections import defaultdict
import math
import statistics

# Approximate crop moisture targets (%) aligned with CropEchoEngine._CROP_BASELINES
CROP_MOISTURE_BANDS = {
    "Wheat": {"min": 35.0, "ideal": 60.0},
    "Paddy": {"min": 65.0, "ideal": 85.0},
    "Cotton": {"min": 25.0, "ideal": 50.0},
}

# Approximate Indian WUE reference benchmarks (kg yield per m^3 water)
REFERENCE_WUE_KG_PER_M3 = {
    "Wheat": 1.15,
    "Paddy": 0.45,
    "Cotton": 0.35,
}

MIN_PEER_COHORT = 3


def _is_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def compute_water_m3(runtime_minutes, flow_lpm):
    """Compute cubic meters pumped from runtime (minutes) and flow rate (L/min)."""
    if not (_is_finite(runtime_minutes) and _is_finite(flow_lpm)):
        raise ValueError("Runtime and flow rate must be finite numbers.")
    if runtime_minutes <= 0 or flow_lpm <= 0:
        raise ValueError("Runtime and flow rate must be greater than zero.")
    return round((float(runtime_minutes) * float(flow_lpm)) / 1000.0, 2)


def recommend_irrigation(crop_type, soil_moisture, forecast_alerts=None):
    """Suggest reducing, maintaining, or increasing pumping using soil & forecast."""
    band = CROP_MOISTURE_BANDS.get(crop_type)
    if not band or not _is_finite(soil_moisture):
        return {
            "action": "unknown",
            "badge": "Insufficient Data",
            "tone": "slate",
            "reason": "Connect moisture readings or log a recent field check to receive a pump suggestion.",
        }

    moisture = float(soil_moisture)
    rain_alert = None
    if isinstance(forecast_alerts, dict) and forecast_alerts.get("available"):
        for alert in forecast_alerts.get("alerts") or []:
            title = str(alert.get("title") or "").lower()
            if "rain" in title:
                rain_alert = alert
                break

    if rain_alert and moisture >= band["min"]:
        return {
            "action": "reduce",
            "badge": "Hold / Reduce Pumping",
            "tone": "green",
            "reason": (
                f"Soil moisture is {moisture:.1f}% (above the {band['min']:.0f}% minimum for {crop_type}) "
                f"and heavy rain is forecasted on {rain_alert.get('date', 'upcoming days')}. "
                "Pause or reduce pumping to save water and electricity."
            ),
        }

    if moisture < band["min"]:
        if rain_alert:
            return {
                "action": "maintain",
                "badge": "Light / Cautious Irrigation",
                "tone": "amber",
                "reason": (
                    f"Soil moisture is low ({moisture:.1f}% < {band['min']:.0f}% for {crop_type}), "
                    f"but rain is forecasted on {rain_alert.get('date', 'upcoming days')}. "
                    "Apply a light cycle instead of full flooding until rainfall arrives."
                ),
            }
        return {
            "action": "increase",
            "badge": "Increase Irrigation",
            "tone": "amber",
            "reason": (
                f"Soil moisture ({moisture:.1f}%) is below the {band['min']:.0f}% minimum for {crop_type} "
                "with no heavy rain alert in the 5-day forecast. Consider running an irrigation cycle."
            ),
        }

    if moisture > band["ideal"] + 5.0:
        return {
            "action": "reduce",
            "badge": "Reduce Pumping",
            "tone": "green",
            "reason": (
                f"Soil moisture ({moisture:.1f}%) is above the ~{band['ideal']:.0f}% target for {crop_type}. "
                "Skip the next pump cycle to prevent water waste and waterlogging."
            ),
        }

    return {
        "action": "maintain",
        "badge": "Maintain Schedule",
        "tone": "slate",
        "reason": (
            f"Soil moisture ({moisture:.1f}%) is within the target range "
            f"({band['min']:.0f}%–{band['ideal']:.0f}%) for {crop_type}."
        ),
    }


def compute_yearly_wue(irrigation_rows, harvest_rows):
    """Aggregate yearly water_m3, yield_tonnes, and WUE (kg/m^3)."""
    water_by_year = defaultdict(float)
    energy_by_year = defaultdict(float)
    yield_by_year = defaultdict(float)

    for row in irrigation_rows:
        yr = row["date"].year
        water_by_year[yr] += float(row["water_m3"])
        if _is_finite(row.get("energy_kwh")):
            energy_by_year[yr] += float(row["energy_kwh"])

    for row in harvest_rows:
        yr = row["date"].year
        yield_by_year[yr] += float(row["yield_tonnes"])

    years = sorted(set(water_by_year) | set(yield_by_year))
    out = []
    for yr in years:
        water = round(water_by_year[yr], 2)
        tonnes = round(yield_by_year[yr], 2)
        energy = round(energy_by_year[yr], 2) if energy_by_year[yr] > 0 else None
        wue = round((tonnes * 1000.0) / water, 3) if water > 0 and tonnes > 0 else None
        out.append({
            "year": yr,
            "water_m3": water,
            "yield_tonnes": tonnes,
            "energy_kwh": energy,
            "wue_kg_per_m3": wue,
        })
    return out


def compute_peer_benchmark(target_wue, peer_wues, min_cohort=MIN_PEER_COHORT):
    """Compare a farm's WUE against an anonymized cohort (never exposing identities)."""
    valid_peers = [float(v) for v in peer_wues if _is_finite(v) and float(v) > 0]
    if not _is_finite(target_wue) or float(target_wue) <= 0:
        return {
            "available": False,
            "cohort_size": len(valid_peers),
            "min_required": min_cohort,
            "message": "Log at least one year with both water pumped and harvest yield to unlock peer comparison.",
        }
    if len(valid_peers) < min_cohort:
        return {
            "available": False,
            "cohort_size": len(valid_peers),
            "min_required": min_cohort,
            "message": (
                f"Need at least {min_cohort} farms with logged water & harvest data "
                f"to show an anonymized benchmark (currently {len(valid_peers)})."
            ),
        }

    target = float(target_wue)
    median_wue = round(statistics.median(valid_peers), 3)
    below_or_equal = sum(1 for v in valid_peers if v <= target)
    percentile = int(round((below_or_equal / len(valid_peers)) * 100))

    if target >= median_wue * 1.1:
        status = "above_median"
    elif target <= median_wue * 0.9:
        status = "below_median"
    else:
        status = "near_median"

    return {
        "available": True,
        "cohort_size": len(valid_peers),
        "median_wue": median_wue,
        "percentile": percentile,
        "status": status,
    }
