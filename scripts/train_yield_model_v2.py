"""Train & compare Model 5 V2 (DES APY + NASA POWER 1997-2023) vs. V1 (lag-only).

Strictly apples-to-apples chronological comparison:
  train <= 2018, val 2019-2020, test >= 2021
Outputs:
  - models/yield_model_bundle_v2.joblib (gitignored)
  - models/yield_model_v2_metadata.json (side-by-side V1 vs V2 test metrics)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from train_yield_model import (
    APY_CSV,
    CAT_FEATURES,
    DEFAULT_SEASON,
    NUMERIC_FEATURES as V1_NUMERIC,
    YIELD_CAPS_T_HA,
    add_past_only_features,
    load_and_clean,
)

REPO = Path(__file__).resolve().parents[1]
WEATHER_CSV = REPO / "datasets" / "weather_nasa_power" / "state_seasonal_weather.csv"
MODELS_DIR = REPO / "models"
BUNDLE_V2_PATH = MODELS_DIR / "yield_model_bundle_v2.joblib"
META_V2_PATH = MODELS_DIR / "yield_model_v2_metadata.json"

WEATHER_FEATURES = [
    "season_rain_mm",
    "season_tmean_c",
    "season_tmax_c",
    "heat_stress_days",
    "dry_days",
    "season_solar",
    "season_rh_pct",
    "rain_anom_ratio",
    "tmax_anom_c",
]
V2_NUMERIC = V1_NUMERIC + WEATHER_FEATURES


def load_weather_with_anomalies(weather_csv: Path) -> pd.DataFrame:
    wdf = pd.read_csv(weather_csv)
    wdf["state_name"] = wdf["state_name"].astype(str).str.strip()
    wdf["season"] = wdf["season"].astype(str).str.strip()
    wdf = wdf.sort_values(["state_name", "season", "year_num"]).copy()

    grp = wdf.groupby(["state_name", "season"])
    # Strictly past-only expanding baseline climatology (no future leakage)
    prior_rain = grp["season_rain_mm"].transform(lambda s: s.expanding().mean().shift(1))
    prior_tmax = grp["season_tmax_c"].transform(lambda s: s.expanding().mean().shift(1))
    wdf["rain_anom_ratio"] = np.where(
        (prior_rain.notna()) & (prior_rain > 10.0),
        wdf["season_rain_mm"] / prior_rain,
        1.0,
    )
    wdf["tmax_anom_c"] = (wdf["season_tmax_c"] - prior_tmax).fillna(0.0)
    return wdf


def build_pipe(num_cols: list[str]) -> Pipeline:
    pre = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_FEATURES),
    ])
    reg = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=25,
        l2_regularization=1.0,
        categorical_features=[len(num_cols), len(num_cols) + 1],
        random_state=42,
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def eval_m(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    if not WEATHER_CSV.exists():
        raise FileNotFoundError(f"Missing {WEATHER_CSV}. Run fetch_nasa_power.py first.")

    df = load_and_clean(APY_CSV)
    wdf = load_weather_with_anomalies(WEATHER_CSV)
    print(f"Loaded APY rows={len(df):,}, NASA POWER seasonal rows={len(wdf):,}")

    models_v2 = {}
    state_lookups = {}
    national_lookups = {}
    comparison = {}

    for crop in ["Wheat", "Paddy", "Cotton"]:
        cdf = add_past_only_features(df[df["crop"] == crop])
        cdf = cdf.dropna(subset=["lag1_yield", "state_hist_mean"]).copy()
        cdf = cdf.merge(
            wdf[["state_name", "year_num", "season"] + WEATHER_FEATURES],
            on=["state_name", "year_num", "season"],
            how="inner",
        )

        train = cdf[cdf["year_num"] <= 2018]
        val = cdf[(cdf["year_num"] >= 2019) & (cdf["year_num"] <= 2020)]
        test = cdf[cdf["year_num"] >= 2021]

        cap = YIELD_CAPS_T_HA[crop]
        v1_pipe = build_pipe(V1_NUMERIC)
        v1_pipe.fit(train[V1_NUMERIC + CAT_FEATURES], train["yield"])
        v1_test_pred = np.clip(v1_pipe.predict(test[V1_NUMERIC + CAT_FEATURES]), 0.05, cap)
        v1_m = eval_m(test["yield"], v1_test_pred)

        v2_pipe = build_pipe(V2_NUMERIC)
        v2_pipe.fit(train[V2_NUMERIC + CAT_FEATURES], train["yield"])
        v2_val_pred = np.clip(v2_pipe.predict(val[V2_NUMERIC + CAT_FEATURES]), 0.05, cap)
        v2_test_pred = np.clip(v2_pipe.predict(test[V2_NUMERIC + CAT_FEATURES]), 0.05, cap)
        v2_val_m = eval_m(val["yield"], v2_val_pred)
        v2_m = eval_m(test["yield"], v2_test_pred)

        delta_r2 = round(v2_m["r2"] - v1_m["r2"], 4)
        delta_mae = round(v2_m["mae"] - v1_m["mae"], 4)
        winner = "V2 (NASA POWER)" if (v2_m["r2"] > v1_m["r2"] or v2_m["mae"] < v1_m["mae"]) else "V1 (lag-only)"
        print(
            f"[{crop}] matched train={len(train):,} val={len(val):,} test={len(test):,}\n"
            f"  V1 (lag-only):   MAE={v1_m['mae']:.4f} | RMSE={v1_m['rmse']:.4f} | R2={v1_m['r2']:.4f}\n"
            f"  V2 (NASA POWER): MAE={v2_m['mae']:.4f} | RMSE={v2_m['rmse']:.4f} | R2={v2_m['r2']:.4f} "
            f"(dMAE={delta_mae:+.4f}, dR2={delta_r2:+.4f}) -> {winner}"
        )

        # Build compact inference lookups using latest 5 years climatology
        default_season = DEFAULT_SEASON[crop]
        recent = cdf[cdf["year_num"] >= 2018]
        s_recent = recent[recent["season"] == default_season]
        if s_recent.empty:
            s_recent = recent

        st_table = {}
        for st, grp in s_recent.groupby("state_name"):
            by_yr = grp.groupby("year_num")["yield"].mean().sort_index()
            vals = by_yr.tolist()
            entry = {
                "season": default_season,
                "lag1_yield": round(float(vals[-1]), 3),
                "lag2_yield": round(float(vals[-2] if len(vals) >= 2 else vals[-1]), 3),
                "hist_mean": round(float(grp["yield"].mean()), 3),
                "median_area": round(float(grp["area"].median()), 1),
            }
            for col in WEATHER_FEATURES:
                val_med = grp[col].median()
                entry[col] = round(float(val_med), 3) if pd.notna(val_med) else 0.0
            st_table[st] = entry

        nat_vals = s_recent.groupby("year_num")["yield"].mean().sort_index().tolist()
        nat_entry = {
            "season": default_season,
            "latest_year": int(s_recent["year_num"].max()),
            "lag1_yield": round(float(nat_vals[-1]), 3),
            "lag2_yield": round(float(nat_vals[-2] if len(nat_vals) >= 2 else nat_vals[-1]), 3),
            "hist_mean": round(float(s_recent["yield"].mean()), 3),
            "median_area": round(float(s_recent["area"].median()), 1),
        }
        for col in WEATHER_FEATURES:
            val_med = s_recent[col].median()
            nat_entry[col] = round(float(val_med), 3) if pd.notna(val_med) else 0.0

        # After honest held-out evaluation on test >= 2021, refit the deployment
        # model on ALL 26 available years (1997-2022) so live predictions include
        # the newest 4 years of climate and seed-technology trends.
        v2_deploy_pipe = build_pipe(V2_NUMERIC)
        v2_deploy_pipe.fit(cdf[V2_NUMERIC + CAT_FEATURES], cdf["yield"])

        models_v2[crop] = v2_deploy_pipe
        state_lookups[crop] = st_table
        national_lookups[crop] = nat_entry
        comparison[crop] = {
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "final_refit_rows": int(len(cdf)),
            "final_refit_years": "1997-2022",
            "v1_test": v1_m,
            "v2_val": v2_val_m,
            "v2_test": v2_m,
            "delta_mae": delta_mae,
            "delta_r2": delta_r2,
            "winner": winner,
        }

    bundle = {
        "schema_version": 2,
        "source": "DES District APY (1997-2023) + NASA POWER Agroclimatology (community=AG)",
        "features": V2_NUMERIC + CAT_FEATURES,
        "weather_features": WEATHER_FEATURES,
        "caps_t_ha": YIELD_CAPS_T_HA,
        "models": models_v2,
        "state_lookups": state_lookups,
        "national_lookups": national_lookups,
    }
    joblib.dump(bundle, BUNDLE_V2_PATH, compress=3)
    META_V2_PATH.write_text(json.dumps({
        "schema_version": 2,
        "source": bundle["source"],
        "model_type": "HistGradientBoostingRegressor (scikit-learn)",
        "weather_features": WEATHER_FEATURES,
        "note": "Chronological V1 vs V2 metrics evaluated strictly on held-out test >= 2021; saved deployment bundle is then refit on all 1997-2022 rows.",
        "crops": comparison,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved -> {BUNDLE_V2_PATH} ({BUNDLE_V2_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Saved -> {META_V2_PATH}")


if __name__ == "__main__":
    main()
