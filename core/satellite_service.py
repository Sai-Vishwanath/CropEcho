"""AgroMonitoring Polygon & Sentinel-2 NDVI V1 client helpers.

All upstream requests use HTTPS with timeouts and redacted error logging
(never printing URLs, appid query parameters, or raw exception strings).
"""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import re
import requests

AGRO_BASE_URL = "https://api.agromonitoring.com/agro/1.0"
MIN_AGRO_AREA_HA = 1.0
MAX_AGRO_AREA_HA = 3000.0
SYNC_COOLDOWN_SECONDS = 12 * 3600
REQUEST_TIMEOUT_SECONDS = 8
_SCENE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_EARTH_RADIUS_M = 6378137.0


class SatelliteError(Exception):
    """Safe, user-facing error from satellite polygon or NDVI operations."""

    def __init__(self, code, message, status_code=502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ring_area_m2(ring):
    """Approximate spherical area (m^2) of a closed [lon, lat] linear ring."""
    if not isinstance(ring, list) or len(ring) < 3:
        return 0.0
    pts = list(ring)
    if pts[0] != pts[-1]:
        pts.append(pts[0])
    total = 0.0
    for i in range(len(pts) - 1):
        p1, p2 = pts[i], pts[i + 1]
        if not (
            isinstance(p1, (list, tuple)) and len(p1) >= 2
            and isinstance(p2, (list, tuple)) and len(p2) >= 2
            and _is_finite_number(p1[0]) and _is_finite_number(p1[1])
            and _is_finite_number(p2[0]) and _is_finite_number(p2[1])
        ):
            raise SatelliteError("invalid_geometry", "Boundary polygon contains invalid coordinates.", 400)
        lon1, lat1 = math.radians(p1[0]), math.radians(p1[1])
        lon2, lat2 = math.radians(p2[0]), math.radians(p2[1])
        total += (lon2 - lon1) * (2.0 + math.sin(lat1) + math.sin(lat2))
    return abs(total * (_EARTH_RADIUS_M ** 2) / 2.0)


def extract_polygon_feature(geojson_obj):
    """Normalize a GeoJSON Polygon/Feature into an AgroMonitoring Feature."""
    if not isinstance(geojson_obj, dict):
        raise SatelliteError("invalid_geometry", "Boundary must be a GeoJSON object.", 400)

    gtype = geojson_obj.get("type")
    if gtype == "Feature":
        geom = geojson_obj.get("geometry")
    elif gtype == "Polygon":
        geom = geojson_obj
    elif gtype == "FeatureCollection":
        features = geojson_obj.get("features")
        if not isinstance(features, list) or len(features) != 1 or not isinstance(features[0], dict):
            raise SatelliteError(
                "unsupported_geometry",
                "Satellite NDVI requires exactly one Polygon boundary per farm.",
                400,
            )
        geom = features[0].get("geometry")
    else:
        raise SatelliteError(
            "unsupported_geometry",
            "Satellite NDVI supports a single Polygon boundary per farm.",
            400,
        )

    if not isinstance(geom, dict) or geom.get("type") != "Polygon":
        raise SatelliteError(
            "unsupported_geometry",
            "Satellite NDVI supports a single Polygon boundary per farm.",
            400,
        )
    coords = geom.get("coordinates")
    if not isinstance(coords, list) or not coords or not isinstance(coords[0], list) or len(coords[0]) < 4:
        raise SatelliteError("invalid_geometry", "Boundary polygon must have at least 4 coordinate pairs.", 400)

    # Ensure outer ring is closed
    norm_coords = []
    for ring in coords:
        if not isinstance(ring, list) or len(ring) < 3:
            raise SatelliteError("invalid_geometry", "Boundary ring is invalid.", 400)
        norm_ring = []
        for pt in ring:
            if not (
                isinstance(pt, (list, tuple)) and len(pt) >= 2
                and _is_finite_number(pt[0]) and _is_finite_number(pt[1])
                and -180.0 <= float(pt[0]) <= 180.0 and -90.0 <= float(pt[1]) <= 90.0
            ):
                raise SatelliteError("invalid_geometry", "Boundary coordinates are out of range.", 400)
            norm_ring.append([float(pt[0]), float(pt[1])])
        if norm_ring[0] != norm_ring[-1]:
            norm_ring.append(list(norm_ring[0]))
        norm_coords.append(norm_ring)

    return {
        "type": "Feature",
        "properties": {},
        "geometry": {"type": "Polygon", "coordinates": norm_coords},
    }


def polygon_area_ha(feature_obj):
    """Compute approximate area in hectares for a normalized Polygon Feature."""
    coords = feature_obj["geometry"]["coordinates"]
    outer = _ring_area_m2(coords[0])
    holes = sum(_ring_area_m2(ring) for ring in coords[1:])
    return max(0.0, outer - holes) / 10_000.0


def geometry_hash(feature_obj):
    """Return stable SHA-256 hash of canonical Polygon geometry."""
    canonical = json.dumps(feature_obj["geometry"], sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_valid_scene_id(scene_id):
    return isinstance(scene_id, str) and bool(_SCENE_ID_RE.fullmatch(scene_id))


def _clamp_optional_float(val, low, high):
    if not _is_finite_number(val):
        return None
    return round(max(low, min(high, float(val))), 4)


def register_polygon(name, geojson_feature, api_key):
    """Register a Polygon Feature with AgroMonitoring and return {id, area_ha}."""
    if not api_key:
        raise SatelliteError("missing_api_key", "AGRO_API_KEY is not configured.", 503)

    url = f"{AGRO_BASE_URL}/polygons"
    payload = {"name": (name or "CropEcho Farm")[:100], "geo_json": geojson_feature}
    try:
        resp = requests.post(
            url,
            params={"appid": api_key},
            json=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as e:
        print(f"Agro polygon register error: {type(e).__name__}")
        raise SatelliteError("provider_error", "Satellite provider could not be reached.", 502) from None

    if resp.status_code not in (200, 201):
        print(f"Agro polygon register error: HTTP {resp.status_code}")
        if resp.status_code == 422:
            raise SatelliteError(
                "polygon_rejected",
                "Satellite provider rejected this boundary (check area >= 1 ha and self-intersections).",
                422,
            )
        raise SatelliteError("provider_error", f"Satellite provider error (HTTP {resp.status_code}).", 502)

    try:
        data = resp.json()
    except ValueError:
        raise SatelliteError("provider_error", "Satellite provider returned invalid JSON.", 502) from None

    poly_id = data.get("id") if isinstance(data, dict) else None
    if not isinstance(poly_id, str) or not poly_id.strip():
        raise SatelliteError("provider_error", "Satellite provider did not return a polygon ID.", 502)

    raw_area = data.get("area")
    area_ha = round(float(raw_area), 3) if _is_finite_number(raw_area) and float(raw_area) >= 0 else None
    return {"id": poly_id.strip(), "area_ha": area_ha}


def fetch_ndvi_history(poly_id, api_key, days=90, now_utc=None):
    """Fetch and validate historical NDVI stats for an AgroMonitoring polygon."""
    if not api_key:
        raise SatelliteError("missing_api_key", "AGRO_API_KEY is not configured.", 503)

    now = now_utc or datetime.now(timezone.utc)
    end_ts = int(now.timestamp())
    start_ts = int((now - timedelta(days=days)).timestamp())
    url = f"{AGRO_BASE_URL}/ndvi/history"

    try:
        resp = requests.get(
            url,
            params={"polyid": poly_id, "start": start_ts, "end": end_ts, "appid": api_key},
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as e:
        print(f"Agro NDVI history error: {type(e).__name__}")
        raise SatelliteError("provider_error", "Could not fetch satellite NDVI history.", 502) from None

    if resp.status_code != 200:
        print(f"Agro NDVI history error: HTTP {resp.status_code}")
        raise SatelliteError("provider_error", f"Satellite NDVI history error (HTTP {resp.status_code}).", 502)

    try:
        raw_items = resp.json()
    except ValueError:
        raise SatelliteError("provider_error", "Satellite NDVI history returned invalid JSON.", 502) from None

    if not isinstance(raw_items, list):
        return []

    parsed = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        dt_raw = item.get("dt")
        stats = item.get("data")
        if not _is_finite_number(dt_raw) or not isinstance(stats, dict):
            continue
        mean_val = _clamp_optional_float(stats.get("mean"), -1.0, 1.0)
        if mean_val is None:
            continue
        try:
            scene_date = datetime.fromtimestamp(float(dt_raw), tz=timezone.utc).date()
        except (OSError, OverflowError, ValueError):
            continue
        source_raw = item.get("source")
        source = str(source_raw).strip()[:20] if source_raw else "s2"
        parsed.append({
            "scene_date": scene_date,
            "source": source or "s2",
            "ndvi_mean": mean_val,
            "ndvi_median": _clamp_optional_float(stats.get("median"), -1.0, 1.0),
            "ndvi_min": _clamp_optional_float(stats.get("min"), -1.0, 1.0),
            "ndvi_max": _clamp_optional_float(stats.get("max"), -1.0, 1.0),
            "ndvi_std": _clamp_optional_float(stats.get("std"), 0.0, 2.0),
            "cloud_cover_pct": _clamp_optional_float(item.get("cl"), 0.0, 100.0),
            "valid_pixel_pct": _clamp_optional_float(item.get("dc"), 0.0, 100.0),
        })

    parsed.sort(key=lambda r: r["scene_date"])
    return parsed


def fetch_latest_ndvi_scene_id(poly_id, api_key, days=90, now_utc=None):
    """Return latest safe scene/image ID from /image/search, or None."""
    if not api_key:
        return None
    now = now_utc or datetime.now(timezone.utc)
    end_ts = int(now.timestamp())
    start_ts = int((now - timedelta(days=days)).timestamp())
    url = f"{AGRO_BASE_URL}/image/search"

    try:
        resp = requests.get(
            url,
            params={"polyid": poly_id, "start": start_ts, "end": end_ts, "appid": api_key},
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as e:
        print(f"Agro image search error: {type(e).__name__}")
        return None

    if resp.status_code != 200:
        print(f"Agro image search error: HTTP {resp.status_code}")
        return None

    try:
        items = resp.json()
    except ValueError:
        return None
    if not isinstance(items, list):
        return None

    best_dt = -1.0
    best_id = None
    for item in items:
        if not isinstance(item, dict):
            continue
        dt_val = item.get("dt")
        tile_url = ((item.get("tile") or {}).get("ndvi")) if isinstance(item.get("tile"), dict) else None
        candidate_id = None
        if isinstance(tile_url, str) and "/ndvi/" in tile_url:
            tail = tile_url.split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1]
            if is_valid_scene_id(tail):
                candidate_id = tail
        if candidate_id and _is_finite_number(dt_val) and float(dt_val) >= best_dt:
            best_dt = float(dt_val)
            best_id = candidate_id
    return best_id


def fetch_ndvi_tile_bytes(image_id, z, x, y, api_key):
    """Proxy an AgroMonitoring NDVI tile PNG so AGRO_API_KEY stays server-side."""
    if not api_key:
        raise SatelliteError("missing_api_key", "AGRO_API_KEY is not configured.", 503)
    if not is_valid_scene_id(image_id):
        raise SatelliteError("invalid_tile", "Invalid satellite scene ID.", 404)
    if not (0 <= z <= 22):
        raise SatelliteError("invalid_tile", "Invalid tile zoom level.", 400)
    max_coord = (1 << z) - 1
    if not (0 <= x <= max_coord and 0 <= y <= max_coord):
        raise SatelliteError("invalid_tile", "Invalid tile coordinates.", 400)

    url = f"{AGRO_BASE_URL}/tile/1.0/ndvi/{z}/{x}/{y}/{image_id}"
    try:
        resp = requests.get(
            url,
            params={"appid": api_key},
            timeout=REQUEST_TIMEOUT_SECONDS,
            allow_redirects=False,
        )
    except requests.RequestException as e:
        print(f"Agro tile fetch error: {type(e).__name__}")
        raise SatelliteError("provider_error", "Could not fetch satellite NDVI tile.", 502) from None

    if resp.status_code != 200:
        print(f"Agro tile fetch error: HTTP {resp.status_code}")
        raise SatelliteError("provider_error", f"Satellite tile error (HTTP {resp.status_code}).", resp.status_code if resp.status_code == 404 else 502)

    ctype = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
    if not ctype.startswith("image/"):
        raise SatelliteError("provider_error", "Satellite tile response was not an image.", 502)
    return resp.content, ctype
