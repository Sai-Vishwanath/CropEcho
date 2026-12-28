"""Train Model 5: Crop Yield ML (Wheat, Paddy, Cotton) on DES APY 1997-2023.

Uses strictly chronological splits (train <= 2018, val 2019-2020, test >= 2021)
and strictly past-only lag/expanding features (no future leakage).
Outputs:
  - models/yield_model_bundle.joblib (gitignored trained models + lookup tables)
  - models/yield_model_metadata.json (metrics vs. persistence baseline)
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

REPO = Path(__file__).resolve().parents[1]
APY_CSV = REPO / "datasets" / "yield_apy" / "crop-seasons.csv"
MODELS_DIR = REPO / "models"
BUNDLE_PATH = MODELS_DIR / "yield_model_bundle.joblib"
META_PATH = MODELS_DIR / "yield_model_metadata.json"

CROP_MAP = {
    "Wheat": "Wheat",
    "Rice": "Paddy",
    "Cotton(Lint)": "Cotton",
}

YIELD_CAPS_T_HA = {
    "Wheat": 12.0,
    "Paddy": 12.0,
    "Cotton": 1.7,  # ~10 bales/ha (170 kg/bale) lint
}

# Upstream DES reports Cotton(Lint) in 170 kg bales, which the India Geodata
# mirror mislabels as 'Tonnes' (e.g. 2.0 bales/ha ~= 0.34 t/ha lint).
COTTON_BALE_TO_TONNE = 0.17

DEFAULT_SEASON = {
    "Wheat": "Rabi",
    "Paddy": "Kharif",
    "Cotton": "Kharif",
}

NUMERIC_FEATURES = [
    "year_num",
    "log_area",
    "lag1_yield",
    "lag2_yield",
    "district_hist_mean",
    "state_hist_mean",
]
CAT_FEATURES = ["state_name", "season"]
ALL_FEATURES = NUMERIC_FEATURES + CAT_FEATURES


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df = df[df["crop_name"].isin(CROP_MAP)].copy()
    df["crop"] = df["crop_name"].map(CROP_MAP)

    df["year_num"] = df["year"].astype(str).str.slice(0, 4).astype(int)
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df["yield"] = pd.to_numeric(df["yield"], errors="coerce")
    missing_prod = df["missing_production"].astype(str).str.lower().isin(["true", "1", "yes"])
    df = df[~missing_prod].copy()
    df = df.dropna(subset=["area", "yield", "state_name", "district_code", "season"])
    df = df[(df["area"] > 0) & (df["yield"] > 0)].copy()

    # Convert DES Cotton(Lint) 170 kg bales/ha -> true tonnes/ha lint
    is_cotton = df["crop"] == "Cotton"
    df.loc[is_cotton, "yield"] = df.loc[is_cotton, "yield"] * COTTON_BALE_TO_TONNE

    keep = pd.Series(False, index=df.index)
    for crop, cap in YIELD_CAPS_T_HA.items():
        keep |= (df["crop"] == crop) & (df["yield"] <= cap)
    df = df[keep].copy()

    df["state_name"] = df["state_name"].astype(str).str.strip()
    df["season"] = df["season"].astype(str).str.strip()
    df["district_code"] = df["district_code"].astype(str).str.strip()
    df["log_area"] = np.log1p(df["area"].astype(float))
    return df


def add_past_only_features(crop_df: pd.DataFrame) -> pd.DataFrame:
    g = crop_df.sort_values(["year_num", "state_name", "district_code", "season"]).copy()

    # Strictly prior-year district lags
    dist_grp = g.groupby(["district_code", "season"], sort=False)["yield"]
    g["lag1_yield"] = dist_grp.shift(1)
    g["lag2_yield"] = dist_grp.shift(2)
    g["district_hist_mean"] = dist_grp.transform(lambda s: s.expanding().mean().shift(1))

    # Strictly prior-year state mean (safe fallback if district is new)
    state_year = (
        g.groupby(["state_name", "season", "year_num"], as_index=False)["yield"]
        .mean()
        .sort_values(["state_name", "season", "year_num"])
    )
    state_year["state_hist_mean"] = (
        state_year.groupby(["state_name", "season"])["yield"]
        .transform(lambda s: s.expanding().mean().shift(1))
    )
    g = g.merge(
        state_year[["state_name", "season", "year_num", "state_hist_mean"]],
        on=["state_name", "season", "year_num"],
        how="left",
    )

    g["lag1_yield"] = g["lag1_yield"].fillna(g["state_hist_mean"])
    g["lag2_yield"] = g["lag2_yield"].fillna(g["lag1_yield"])
    g["district_hist_mean"] = g["district_hist_mean"].fillna(g["state_hist_mean"])
    return g


def build_pipeline() -> Pipeline:
    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CAT_FEATURES,
            ),
        ]
    )
    reg = HistGradientBoostingRegressor(
        max_iter=250,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=25,
        l2_regularization=1.0,
        categorical_features=[len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + 1],
        random_state=42,
    )
    return Pipeline([("pre", pre), ("reg", reg)])


def eval_metrics(y_true, y_pred) -> dict:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    if not APY_CSV.exists():
        raise FileNotFoundError(f"APY dataset not found at {APY_CSV}")

    print(f"Loading {APY_CSV} ...")
    df = load_and_clean(APY_CSV)
    print(f"Cleaned rows across Wheat/Paddy/Cotton: {len(df):,}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    models = {}
    state_lookups = {}
    national_lookups = {}
    metrics_summary = {}

    for crop in ["Wheat", "Paddy", "Cotton"]:
        cdf = add_past_only_features(df[df["crop"] == crop])
        # Drop very first observation with no prior state/district history
        cdf = cdf.dropna(subset=["lag1_yield", "state_hist_mean"]).copy()

        train = cdf[cdf["year_num"] <= 2018]
        val = cdf[(cdf["year_num"] >= 2019) & (cdf["year_num"] <= 2020)]
        test = cdf[cdf["year_num"] >= 2021]

        pipe = build_pipeline()
        pipe.fit(train[ALL_FEATURES], train["yield"])

        val_pred = np.clip(pipe.predict(val[ALL_FEATURES]), 0.05, YIELD_CAPS_T_HA[crop])
        test_pred = np.clip(pipe.predict(test[ALL_FEATURES]), 0.05, YIELD_CAPS_T_HA[crop])
        naive_pred = test["lag1_yield"].to_numpy()

        val_m = eval_metrics(val["yield"], val_pred)
        test_m = eval_metrics(test["yield"], test_pred)
        naive_m = eval_metrics(test["yield"], naive_pred)

        # Build compact inference lookup from latest 5 years (<= 2022)
        recent = cdf[cdf["year_num"] >= 2018]
        default_season = DEFAULT_SEASON[crop]
        season_recent = recent[recent["season"] == default_season]
        if season_recent.empty:
            season_recent = recent

        state_table = {}
        for st, grp in season_recent.groupby("state_name"):
            by_yr = grp.groupby("year_num")["yield"].mean().sort_index()
            vals = by_yr.tolist()
            state_table[st] = {
                "season": default_season,
                "lag1_yield": round(float(vals[-1]), 3),
                "lag2_yield": round(float(vals[-2] if len(vals) >= 2 else vals[-1]), 3),
                "hist_mean": round(float(grp["yield"].mean()), 3),
                "median_area": round(float(grp["area"].median()), 1),
            }

        nat_by_yr = season_recent.groupby("year_num")["yield"].mean().sort_index().tolist()
        national_lookups[crop] = {
            "season": default_season,
            "latest_year": int(season_recent["year_num"].max()),
            "lag1_yield": round(float(nat_by_yr[-1]), 3),
            "lag2_yield": round(float(nat_by_yr[-2] if len(nat_by_yr) >= 2 else nat_by_yr[-1]), 3),
            "hist_mean": round(float(season_recent["yield"].mean()), 3),
            "median_area": round(float(season_recent["area"].median()), 1),
        }

        models[crop] = pipe
        state_lookups[crop] = state_table
        metrics_summary[crop] = {
            "unit": "tonnes/hectare (Cotton is lint)",
            "default_season": default_season,
            "train_rows": int(len(train)),
            "val_rows": int(len(val)),
            "test_rows": int(len(test)),
            "train_years": "<= 2018",
            "val_years": "2019-2020",
            "test_years": "2021-2022",
            "val_metrics": val_m,
            "test_metrics": test_m,
            "naive_persistence_test": naive_m,
        }
        print(
            f"[{crop}] train={len(train):,} val={len(val):,} test={len(test):,} | "
            f"Test MAE={test_m['mae']:.3f} RMSE={test_m['rmse']:.3f} R2={test_m['r2']:.3f} "
            f"(vs naive persistence MAE={naive_m['mae']:.3f}, R2={naive_m['r2']:.3f})"
        )

    bundle = {
        "schema_version": 1,
        "source": "DES District APY / India Geodata crop-seasons.csv (1997-2023)",
        "features": ALL_FEATURES,
        "caps_t_ha": YIELD_CAPS_T_HA,
        "models": models,
        "state_lookups": state_lookups,
        "national_lookups": national_lookups,
    }
    joblib.dump(bundle, BUNDLE_PATH, compress=3)
    META_PATH.write_text(json.dumps({
        "schema_version": 1,
        "source": bundle["source"],
        "model_type": "HistGradientBoostingRegressor (scikit-learn)",
        "note": "Regional district-season baseline trained on DES APY 1997-2023. Not a live sensor yield model.",
        "crops": metrics_summary,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved bundle -> {BUNDLE_PATH} ({BUNDLE_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Saved metadata -> {META_PATH}")


if __name__ == "__main__":
    main()
