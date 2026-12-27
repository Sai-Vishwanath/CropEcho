# Satellite Imagery & NDVI Integration Options for CropEcho

**Context:** Flask 3 + SQLAlchemy 2 + SQLite (WAL) + Leaflet GeoJSON (`Farm.boundary_coords`), targeting Indian farms (Guntur, Ludhiana, Nagpur). CropEcho already holds `AGRO_API_KEY` (`app.py`, `core/sensor_engine.py` soil endpoint) and runs `requests` + `numpy` on Windows (**Python 3.14** observed in `core/__pycache__`).

---

## 1. Side-by-Side Comparison

| Dimension | AgroMonitoring (OpenWeather) | CDSE / Sentinel Hub (Process & Statistical) | Microsoft Planetary Computer (STAC) | Google Earth Engine (GEE) |
| :--- | :--- | :--- | :--- | :--- |
| **Free Tier** | Free account available. Min `1 ha`, max `3,000 ha` per polygon. *Total `1,000 ha` & `60 calls/min` caps cited by third-party wrappers — verify live on pricing page.* | **10,000 req/mo**, **10,000 PU/mo**, **300 req/min**, **300 PU/min** (resets 1st of month, no rollover). | Free anonymous STAC + Azure Blob COG access; public SAS tokens (~24h TTL); **exact req/min limit not publicly fixed** (throttled with HTTP `429`). | Free only for qualifying **non-commercial** use (enters throttled *Restricted Mode* on quota exhaustion). Commercial: Limited (PAYG), Basic (`$500/mo`), Pro (`$2,000/mo`). |
| **Real NDVI Tiles?** | **Yes** — ready-made Leaflet XYZ tile URLs (`{z}/{x}/{y}`) per scene. | **Yes** — Process API returns PNG/GeoTIFF for AOI bbox (`evalscript`); not pre-tiled XYZ unless proxied/rendered. | **No built-in tile server** — must read COGs and render PNG/overlay yourself. | **Yes** — dynamic tile URLs via `getMapId()`, but requires auth/backend proxy & commercial plan for production. |
| **Historical Time Series?** | **Yes** (`ndvi/history` returns `mean/median/min/max/std/p25/p75`). Deep archive back to 2001 restricted to paid plans; *exact free retention unverified.* | **Yes** — Statistical API returns aggregated JSON stats directly from full Sentinel-2 L2A archive. | **Yes** — full Sentinel-2 L2A COG archive back to 2015, computed client-side. | **Yes** — deep multi-sensor archives, server-side compute. |
| **Cloud Masking** | Scene-level `cl` + `dc` %; free tier reportedly filters strictly / drops cloudy scenes (*verify on live account*). | **Pixel-level via `SCL` band** inside server-side `evalscript` + `dataMask`. | **Scene-level `eo:cloud_cover` + pixel-level `SCL` band** client-side. | Pixel-level (`SCL` / Cloud Score+ / QA60) server-side. |
| **Setup Effort** | **Low** — already have `AGRO_API_KEY` + `requests`. | **Low–Medium** — register free CDSE account, create OAuth2 client; pure HTTP `requests` (no GDAL needed). | **Medium–High** — `pystac-client` + `planetary-computer` + `rasterio`/`odc-stac`, CRS clipping & Baseline 04.00 offset handling. | **High** — GCP project, billing/registration, service account auth, GEE Python API, commercial review. |
| **Commercial License Risk** | Paid tiers required beyond free limits/deep archives (OpenWeather/AgroMonitoring ToS). | **Low** — Copernicus Sentinel data is open for commercial use with attribution; CDSE quotas apply. | **Low** — Copernicus Sentinel-2 data open with attribution; Azure service terms apply. | **High** — free tier explicitly forbids commercial, fee-for-service, or revenue-generating apps. |
| **Windows Compatibility** | **Excellent** (pure REST via `requests`). | **Excellent** (pure REST via `requests` — avoids native C deps). | **Poor on `pip` / Python 3.14** — `rasterio` depends on GDAL/PROJ/GEOS binary wheels; often requires Conda-forge or Python 3.10–3.12. | **Good** (`earthengine-api` is pure Python, mostly HTTP). |

---

## 2. Option Deep Dives

### Option A: AgroMonitoring Polygon + Imagery / NDVI History API
- **Base URL:** `https://api.agromonitoring.com/agro/1.0` (auth via `?appid=AGRO_API_KEY`).
- **Workflow (GeoJSON → Tiles & Time Series):**
  1. **Register polygon:** `POST /polygons?appid={key}` with GeoJSON `Polygon` (`[lon, lat]` order, no self-intersections). Store returned `id` (`polyid`) and server-calculated `area` (ha). CRUD: `GET/PUT/DELETE /polygons/{id}`.
  2. **Poll imagery scenes:** `GET /image/search?polyid={id}&start={unix}&end={unix}&appid={key}` → returns scene metadata, cloud cover, `stats`, GeoTIFF/PNG links, and ready-to-mount Leaflet XYZ tile template:
     `https://api.agromonitoring.com/agro/1.0/tile/1.0/ndvi/{z}/{x}/{y}/{image_id}?appid={key}`
  3. **Poll NDVI history:** `GET /ndvi/history?polyid={id}&start={unix}&end={unix}&appid={key}` (optional: `type=s2|l8`, `clouds_max`, `coverage_min`, `zoom`). Returns per-date `{dt, source, dc, cl, data: {min, max, mean, median, std, p25, p75}}`.
- **Key Indian smallholder gotcha:** **Minimum polygon size is `1 ha` (~2.47 acres).** Many plots in Guntur, Ludhiana, and Nagpur are smaller; if rejected, V1 must either buffer to ≥1 ha (and label as neighborhood/buffered estimate) or fall back to V2.
- **Unverified / account-specific limits:** Official pricing portal should be checked for your live key's total hectare cap, daily/per-minute call limit, and free retention window; outside pre-downloaded zones, free polygons may take **several days** to backfill imagery.
- **Pros:** Zero new dependencies; fastest path to real Leaflet NDVI tiles using the existing key.
- **Cons:** Exposing `appid` in browser tile URLs leaks the API key (proxy tiles or note risk); `1 ha` minimum; opaque cloud masking & retention; vendor lock-in.

### Option B: Copernicus Data Space Ecosystem (CDSE) / Sentinel Hub APIs
- **Auth (OAuth2 client credentials):** `POST https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`. Access tokens last **10 minutes** (refreshable within 60 min); cache token in memory with expiry margin.
- **Endpoints (`sentinel-2-l2a`, 10m bands `B04` Red, `B08` NIR; 20m `SCL`):**
  - **Statistical API:** `POST https://sh.dataspace.copernicus.eu/statistics/v1` (also referenced under `/api/v1/statistics` in legacy docs — confirm live route) — returns server-aggregated NDVI stats (`mean`, `min`, `max`, `stDev`, histogram) per `aggregationInterval` (e.g., `P5D` / `P1D`) as JSON. Minimum cost: **0.01 PU/req**.
  - **Process API:** `POST https://sh.dataspace.copernicus.eu/api/v1/process` — returns a clipped NDVI PNG/GeoTIFF for a Leaflet `L.imageOverlay` (or true-color preview). Minimum cost: **0.005 PU/req**.
- **`SCL` Cloud Masking (valid classes in Evalscript v3):** Keep only clear land/water pixels as needed (`4` VEGETATION, `5` NOT_VEGETATED, optionally `6` WATER); **mask out** `0` NO_DATA, `1` SATURATED_DEFECTIVE, `2` CAST_SHADOW, `3` CLOUD_SHADOWS, `7` UNCLASSIFIED, `8` CLOUD_MEDIUM_PROBABILITY, `9` CLOUD_HIGH_PROBABILITY, `10` THIN_CIRRUS, `11` SNOW_ICE. Always return `dataMask` in Statistical API evalscripts.
- **Python usage:** Plain `requests` + JSON payload (no `sentinelhub` SDK or GDAL required). Works identically on Windows Python 3.14 and Linux `gunicorn`.
- **Pros:** **Handles <1 ha smallholder plots cleanly** (no 1 ha floor); pixel-accurate `SCL` masking; 10,000 req / 10,000 PU monthly free quota covers hundreds of farms easily if cached; open commercial Sentinel license with attribution.
- **Cons:** Must cache OAuth tokens and handle `429` backoff; Evalscript learning curve; Process API produces polygon-bounded rasters rather than slippy XYZ tiles.

### Option C: Microsoft Planetary Computer STAC API
- **Endpoints:** STAC search at `https://planetarycomputer.microsoft.com/api/stac/v1` (`collections=["sentinel-2-l2a"]`); Azure Blob signing via `https://planetarycomputer.microsoft.com/api/sas/v1/sign`.
- **Auth & signing:** No account required. Subscription keys are **deprecated** in favor of public container-level SAS tokens (~24h lifetime); code must inspect `msft:expiry` / `se` and refresh dynamically. Use `pystac-client` with `modifier=planetary_computer.sign_inplace`.
- **NDVI computation & critical gotchas:**
  1. Filter metadata first: `query={"eo:cloud_cover": {"lt": 30}}` and `intersects=geojson_geometry`.
  2. Read only bands `B04` (Red), `B08` (NIR), and `SCL` via `odc-stac` or `rasterio` windowed reads (avoid downloading full 100×100 km scenes!).
  3. **ESA Processing Baseline 04.00+ offset (post Jan 2022):** Reflectance DN values include `BOA_ADD_OFFSET = -1000`. Apply `(DN + offset) / 10000.0` before computing `(B08 - B04) / (B08 + B04)` — skipping this severely biases NDVI on dark/bare Indian fields!
  4. Apply `SCL` mask (same codes as Option B) and handle CRS reprojection (EPSG:4326 GeoJSON → scene UTM zone).
- **Pros:** Zero monthly PU caps; full direct access to raw COGs; great for offline ML training or bulk backfill.
- **Cons:** Heavy native stack (`rasterio`/GDAL/PROJ) — **fragile with `pip` on Windows Python 3.14**; high cross-region egress latency outside Azure West Europe; unsuited for low-latency web servers.

### Option D: Google Earth Engine (GEE)
- **Licensing:** Free strictly for academic/research/non-profit use (monthly EECU-hour cap; drops to throttled *Restricted Mode*). Commercial/revenue apps require GCP Commercial plans (`Limited` PAYG with no SLA, `Basic` ~$500/mo, `Professional` ~$2,000/mo, `Premium` custom; baseline ~$0.40/EECU-hr).
- **Verdict:** **Skip for CropEcho.** Commercial licensing barrier + GCP/service-account overhead outweigh any advantage over CDSE/Planetary Computer for single-farm NDVI monitoring.

---

## 3. Recommended Architecture for CropEcho

- **Immediate V1 (ship fast with existing `AGRO_API_KEY`):**
  1. Register each `Farm` GeoJSON polygon (when `area >= 1.0 ha`) via AgroMonitoring `/polygons` and persist `provider_poly_id`.
  2. Proxy NDVI tiles through a Flask route (`/api/farms/<id>/ndvi-tile/<image_id>/<z>/<x>/<y>.png`) with cache headers — **never expose `AGRO_API_KEY` in client JS**.
  3. Handle `<1 ha` Indian plots explicitly (show clear notice or skip registration rather than sending invalid polygons).
- **Scalable V2 (recommended primary provider):**
  - Switch provider adapter to **CDSE Sentinel Hub** (`Statistical API` for time series + `Process API` for clipped NDVI overlay PNG). Zero native C/GDAL dependencies, works natively on Python 3.14/Windows, no `1 ha` minimum, pixel-level `SCL` masking, generous 10k req/PU free quota.
  - Keep **Planetary Computer** strictly as an optional **offline/batch backfill or ML script** (in a separate Conda env) if you ever exceed CDSE quotas.

### Suggested SQLite / SQLAlchemy Schema Sketch

```python
class SatellitePolygon(db.Model):
    __tablename__ = 'satellite_polygon'
    id = db.Column(db.Integer, primary_key=True)
    farm_id = db.Column(db.Integer, db.ForeignKey('farm.id', ondelete='CASCADE'), nullable=False, index=True)
    provider = db.Column(db.String(20), nullable=False)            # 'agromonitoring' | 'cdse'
    provider_poly_id = db.Column(db.String(128), nullable=True)    # null for CDSE (stateless AOI)
    area_ha = db.Column(db.Float, nullable=True)
    geometry_hash = db.Column(db.String(64), nullable=False)       # SHA-256 of canonical GeoJSON
    sync_status = db.Column(db.String(20), default='pending')      # 'pending' | 'ready' | 'too_small' | 'error'
    last_synced_at = db.Column(db.DateTime, nullable=True)
    __table_args__ = (db.UniqueConstraint('farm_id', 'provider', name='uq_sat_poly_farm_provider'),)

class NdviObservation(db.Model):
    __tablename__ = 'ndvi_observation'
    id = db.Column(db.Integer, primary_key=True)
    polygon_id = db.Column(db.Integer, db.ForeignKey('satellite_polygon.id', ondelete='CASCADE'), nullable=False)
    scene_date = db.Column(db.Date, nullable=False)                # Sentinel-2 revisit ~5 days
    source = db.Column(db.String(20), nullable=False)              # 's2' | 'l8' | 'cdse-s2l2a'
    scene_id = db.Column(db.String(128), nullable=True)            # Agro image_id or STAC item id
    ndvi_mean = db.Column(db.Float, nullable=True)
    ndvi_median = db.Column(db.Float, nullable=True)
    ndvi_min = db.Column(db.Float, nullable=True)
    ndvi_max = db.Column(db.Float, nullable=True)
    ndvi_std = db.Column(db.Float, nullable=True)
    cloud_cover_pct = db.Column(db.Float, nullable=True)           # 0-100
    valid_pixel_pct = db.Column(db.Float, nullable=True)           # 0-100 (after SCL mask)
    overlay_path = db.Column(db.String(255), nullable=True)        # cached PNG/tile metadata
    fetched_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))
    __table_args__ = (
        db.UniqueConstraint('polygon_id', 'scene_date', 'source', name='uq_ndvi_poly_date_src'),
        db.Index('ix_ndvi_obs_poly_date', 'polygon_id', 'scene_date'),
    )
```

### Caching Strategy & What NOT to Block on HTTP Requests
- **Never block Flask request handlers on:** polygon backfill waiting (AgroMonitoring can take days), `image/search` + `ndvi/history` historical scans, CDSE OAuth + multi-month Statistical API calls, Process API PNG rendering, or COG downloads.
- **Sync pattern:** Page loads & `/api/farms/<id>/ndvi` **read SQLite only** and return `last_synced_at` + `sync_status`. Trigger refreshes in a **background thread/job** (or scheduled script / APScheduler / cron) with per-farm cooldown (**≥ 12–24h** — Sentinel-2 revisits every ~5 days, so polling hourly wastes quota!).
- **Cache artifacts:** Persist Process API NDVI PNG overlays on disk (immutable per `scene_date` + `geometry_hash`) with `Cache-Control: public, max-age=86400`; cache CDSE OAuth tokens in memory for ~8 min; back off exponentially on HTTP `429`/`5xx` (repo already has `tenacity==9.1.4`).
- **Keep `geometry_hash`:** Invalidate/re-sync `SatellitePolygon` and observations only when `Farm.boundary_coords` actually changes.

---

## 4. Primary Sources
- **AgroMonitoring API (Polygons, Images, NDVI History, Pricing):**
  - https://agromonitoring.com/api
  - https://api.agromonitoring.com/agro/1.0/polygons
  - https://api.agromonitoring.com/agro/1.0/ndvi/history
  - https://agromonitoring.com/price *(also referenced at `/pricing`; verify live free-tier ha/call limits here)*
- **Copernicus Data Space Ecosystem (CDSE) / Sentinel Hub:**
  - Quotas & PU limits: https://documentation.dataspace.copernicus.eu/Quotas.html
  - OAuth token endpoint: `https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`
  - Process & Statistical APIs: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Statistical.html and https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process.html
  - Sentinel-2 L2A & SCL classification: https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel2.html
- **Microsoft Planetary Computer:**
  - Sentinel-2 L2A dataset: https://planetarycomputer.microsoft.com/dataset/sentinel-2-l2a
  - SAS tokens & auth policy: https://planetarycomputer.microsoft.com/docs/concepts/sas
  - STAC quickstart: https://planetarycomputer.microsoft.com/docs/quickstarts/reading-stac
- **Google Earth Engine:**
  - Pricing & commercial tiers: https://cloud.google.com/earth-engine/pricing
