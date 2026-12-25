from collections import OrderedDict
from datetime import datetime, timezone
import math
import random
import threading
import time
import requests

_CACHE_TTL_SECONDS = 600
_NEGATIVE_CACHE_TTL_SECONDS = 60
_MAX_CACHE_ENTRIES = 256
_FAILED = object()
_CACHE_LOCK = threading.Lock()
_WEATHER_CACHE = OrderedDict()
_SATELLITE_CACHE = OrderedDict()


def _is_finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _get_cached(cache, key):
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if now >= expires_at:
            del cache[key]
            return None
        cache.move_to_end(key)
        if value is _FAILED:
            return _FAILED
        return dict(value)


def _set_cached(cache, key, value, ttl=_CACHE_TTL_SECONDS):
    expires_at = time.monotonic() + ttl
    stored = _FAILED if value is _FAILED else dict(value)
    with _CACHE_LOCK:
        cache[key] = (expires_at, stored)
        cache.move_to_end(key)
        while len(cache) > _MAX_CACHE_ENTRIES:
            cache.popitem(last=False)


def _parse_weather_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid weather payload")
    main = payload.get("main")
    wind = payload.get("wind")
    if not isinstance(main, dict) or not isinstance(wind, dict):
        raise ValueError("Missing weather sections")

    temp = main.get("temp")
    humidity = main.get("humidity")
    wind_speed = wind.get("speed")
    if not (_is_finite_number(temp) and _is_finite_number(humidity) and _is_finite_number(wind_speed)):
        raise ValueError("Invalid numeric weather fields")

    rain_obj = payload.get("rain")
    if rain_obj is None:
        rain_1h = 0.0
    elif isinstance(rain_obj, dict):
        raw_rain = rain_obj.get("1h", 0)
        if raw_rain is None:
            rain_1h = 0.0
        elif _is_finite_number(raw_rain):
            rain_1h = float(raw_rain)
        else:
            raise ValueError("Invalid rain.1h field")
    else:
        raise ValueError("Invalid rain section")

    return {
        "temp": float(temp),
        "humidity": float(humidity),
        "rain": rain_1h,
        "wind_speed": float(wind_speed) * 3.6,  # Converted to km/h for alerts
        "uvi": 5,  # Fallback if OneCall isn't enabled
    }


def _parse_satellite_payload(payload):
    if not isinstance(payload, dict):
        raise ValueError("Invalid satellite payload")
    moisture = payload.get("moisture")
    t0 = payload.get("t0")
    if not (_is_finite_number(moisture) and _is_finite_number(t0)):
        raise ValueError("Invalid numeric satellite fields")
    return {
        "moisture": float(moisture) * 100.0,
        "surface_temp": float(t0) - 273.15,
    }


class CropEchoEngine:
    _CROP_BASELINES = {
        "Wheat": {"min": 35, "ideal": 60, "n": 15, "p": 12, "k": 20},
        "Paddy": {"min": 65, "ideal": 85, "n": 25, "p": 18, "k": 15},
        "Cotton": {"min": 25, "ideal": 50, "n": 12, "p": 10, "k": 25},
    }

    def __init__(self, lat, lon, crop_type="Wheat", agro_api_key=None, weather_api_key=None):
        self.lat = lat
        self.lon = lon
        self.crop_type = crop_type

        self.agro_api_key = agro_api_key
        self.weather_api_key = weather_api_key

        self.weather_data = self._get_weather()
        self._ground_truth = None
        self._ground_truth_loaded = False

    @property
    def ground_truth(self):
        """Lazily fetches AgroMonitoring surface soil truth only when needed."""
        if not self._ground_truth_loaded:
            self._ground_truth = self._get_satellite_ground_truth()
            self._ground_truth_loaded = True
        return self._ground_truth

    def _get_weather(self):
        """Fetches live weather using the OpenWeather key."""
        if not self.weather_api_key:
            return {"temp": 32, "humidity": 45, "rain": 0, "wind_speed": 10, "uvi": 8}

        fallback = {"temp": 28, "humidity": 50, "rain": 0, "wind_speed": 10, "uvi": 5}
        cache_key = (round(self.lat, 3), round(self.lon, 3))
        cached = _get_cached(_WEATHER_CACHE, cache_key)
        if cached is _FAILED:
            return fallback
        if cached is not None:
            return cached

        try:
            url = (
                f"https://api.openweathermap.org/data/2.5/weather"
                f"?lat={self.lat}&lon={self.lon}&appid={self.weather_api_key}&units=metric"
            )
            http_response = requests.get(url, timeout=5)
            if http_response.status_code != 200:
                print(f"Weather Fetch Error: HTTP {http_response.status_code}")
                _set_cached(_WEATHER_CACHE, cache_key, _FAILED, ttl=_NEGATIVE_CACHE_TTL_SECONDS)
                return fallback
            data = _parse_weather_payload(http_response.json())
            _set_cached(_WEATHER_CACHE, cache_key, data, ttl=_CACHE_TTL_SECONDS)
            return dict(data)
        except Exception as e:
            print(f"Weather Fetch Error: {type(e).__name__}")
            _set_cached(_WEATHER_CACHE, cache_key, _FAILED, ttl=_NEGATIVE_CACHE_TTL_SECONDS)
            return fallback

    def _get_satellite_ground_truth(self):
        """Fetches surface soil moisture/temperature from AgroMonitoring API."""
        if not self.agro_api_key:
            return None

        cache_key = (round(self.lat, 3), round(self.lon, 3))
        cached = _get_cached(_SATELLITE_CACHE, cache_key)
        if cached is _FAILED:
            return None
        if cached is not None:
            return cached

        try:
            url = (
                f"https://api.agromonitoring.com/agro/1.0/soil"
                f"?lat={self.lat}&lon={self.lon}&appid={self.agro_api_key}"
            )
            response = requests.get(url, timeout=5)
            if response.status_code != 200:
                print(f"Satellite Data Error: HTTP {response.status_code}")
                _set_cached(_SATELLITE_CACHE, cache_key, _FAILED, ttl=_NEGATIVE_CACHE_TTL_SECONDS)
                return None
            data = _parse_satellite_payload(response.json())
            _set_cached(_SATELLITE_CACHE, cache_key, data, ttl=_CACHE_TTL_SECONDS)
            return dict(data)
        except Exception as e:
            print(f"Satellite Data Error: {type(e).__name__}")
            _set_cached(_SATELLITE_CACHE, cache_key, _FAILED, ttl=_NEGATIVE_CACHE_TTL_SECONDS)
            return None

    def fetch_weather_alerts(self):
        """Evaluates cached weather data against Wheat agronomic thresholds."""
        if self.crop_type != "Wheat":
            return {"active": False}

        data = self.weather_data
        if not data:
            return {"active": False}

        temp = data.get("temp", 25)
        wind = data.get("wind_speed", 0)
        rain = data.get("rain", 0)

        # --- AGRONOMIC THRESHOLDS FOR WHEAT ---
        if temp < 4.0:
            return {
                "active": True,
                "title": "Frost Warning",
                "message": f"Local temp dropped to {temp}°C. High risk of frost damage.",
                "type": "warning",
            }
        elif temp > 35.0:
            return {
                "active": True,
                "title": "Heat Stress Alert",
                "message": f"Temperature spiked to {temp}°C. Monitor soil moisture.",
                "type": "danger",
            }
        elif wind > 40.0:
            return {
                "active": True,
                "title": "High Wind Alert",
                "message": f"Winds detected at {round(wind, 1)} km/h. Risk of crop lodging.",
                "type": "warning",
            }
        elif rain > 15.0:
            return {
                "active": True,
                "title": "Heavy Rain Warning",
                "message": f"Intense rainfall ({rain}mm/hr). Check drainage.",
                "type": "danger",
            }

        return {"active": False}

    def get_growth_stage(self, sowing_date_str="2026-01-15"):
        if self.crop_type != "Wheat":
            return "N/A (Wheat only)", 0

        try:
            sowing_date = datetime.strptime(sowing_date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            days_since_sowing = max(0, (now - sowing_date).days)
        except (TypeError, ValueError):
            days_since_sowing = 0

        # --- THE GDD PHYSICS UPGRADE ---
        T_base = 5.0  # Wheat stops growing below 5°C

        # Get the live temperature from your OpenWeather cache
        current_temp = self.weather_data.get("temp", 25.0)

        # Estimate the daily average (Current temp is usually the daytime high, so we subtract 4°C to estimate the 24hr average)
        estimated_daily_avg = max(T_base, current_temp - 4.0)

        # Calculate daily heat accumulation
        daily_gdd = estimated_daily_avg - T_base

        # Total heat accumulated since the seeds were planted
        accumulated_gdd = days_since_sowing * daily_gdd

        # Wheat Growth Stages mapped to GDD Thermodynamics instead of pure days
        if accumulated_gdd < 150:
            return "Germination", 1
        if accumulated_gdd < 500:
            return "Leaf Development", 2
        if accumulated_gdd < 1000:
            return "Tillering", 3
        if accumulated_gdd < 1500:
            return "Stem Elongation", 4
        if accumulated_gdd < 2100:
            return "Flowering", 5

        return "Ripening", 6

    # --- THE YIELD PREDICTION ENGINE ---
    def predict_yield(self, moisture, ndvi):
        """Calculates estimated yield (tonnes/hectare) based on environmental stress factors."""
        if self.crop_type != "Wheat":
            return "N/A"  # We will unlock Cotton and Paddy in V2

        baseline_yield = 4.5  # Optimal tonnes per hectare for Indian Wheat

        # 1. Heat Penalty: Wheat loses yield potential above 30 degrees Celsius
        temp = self.weather_data.get("temp", 25.0)
        heat_penalty = max(0, (temp - 30.0) * 0.12)

        # 2. Drought Penalty: Soil moisture dropping below 40% hurts grain filling
        moisture_penalty = 0
        if moisture < 40.0:
            moisture_penalty = (40.0 - moisture) * 0.05

        # 3. Biological Health Multiplier (NDVI)
        health_factor = min(1.2, max(0.3, ndvi / 0.65))

        # Final Calculation
        projected = (baseline_yield - heat_penalty - moisture_penalty) * health_factor

        # Clamp to realistic agronomic extremes (0.5 minimum to 6.5 absolute maximum)
        final_yield = max(0.5, min(6.5, projected))

        return round(final_yield, 2)

    # --- SUSTAINABILITY & ESG TRACKER ---
    def get_sustainability_metrics(self, projected_yield):
        """Calculates Water Use Efficiency (WUE) and generates an ESG sustainability score."""
        if self.crop_type != "Wheat" or projected_yield == "N/A" or not _is_finite_number(projected_yield):
            return {"wue_score": "N/A", "status": "Pending", "water_used_m3": "N/A"}

        # 1. Estimate Water Consumption (Cubic Meters per Hectare)
        # Base water needed for healthy wheat is ~4000 m³/ha (4 million liters)
        base_water = 4000

        # Thermodynamics: Extreme heat increases crop transpiration and soil evaporation
        temp = self.weather_data.get("temp", 25.0)
        heat_evaporation_factor = max(0, (temp - 25.0) * 85)  # Adds 85 m³ of water loss per degree over 25°C

        total_water_used = base_water + heat_evaporation_factor

        # 2. Calculate WUE: Kilograms of wheat produced per 1,000 Liters (1 m³) of water
        # projected_yield is in tonnes (1 tonne = 1000 kg)
        yield_kg = projected_yield * 1000
        wue = yield_kg / total_water_used

        # 3. Benchmark against Indian Regional Average (approx 1.15 kg/m³)
        if wue >= 1.2:
            status = "High Efficiency"
        elif wue >= 0.85:
            status = "Average"
        else:
            status = "Low Efficiency"

        return {
            "wue_score": round(wue, 2),
            "status": status,
            "water_used_m3": int(total_water_used),
        }

    def _compute_soil_moisture(self, profile):
        if self.ground_truth:
            base_moisture = self.ground_truth["moisture"]
        else:
            temp = self.weather_data["temp"]
            uvi = self.weather_data["uvi"]
            hum = self.weather_data["humidity"]
            evaporation = (temp * 0.15) + (uvi * 0.2) - (hum * 0.08)
            base_moisture = profile["ideal"] - evaporation

        return round(max(10, min(98, base_moisture)), 2)

    def generate_sensor_data(self):
        """Fuses optional satellite surface soil data with physics logic."""
        temp = self.weather_data["temp"]
        profile = self._CROP_BASELINES.get(self.crop_type, self._CROP_BASELINES["Wheat"])
        final_moisture = self._compute_soil_moisture(profile)

        return {
            "crop": self.crop_type,
            "soil_moisture": final_moisture,
            "soil_temp": round(temp - 1.5, 2),
            "nitrogen": round(profile["n"] + random.uniform(-2, 2), 1),
            "phosphorus": round(profile["p"] + random.uniform(-1, 1), 1),
            "potassium": round(profile["k"] + random.uniform(-3, 3), 1),
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }

    def get_satellite_mock(self):
        profile = self._CROP_BASELINES.get(self.crop_type, self._CROP_BASELINES["Wheat"])
        moisture = self._compute_soil_moisture(profile)
        if moisture == 0:
            return 0.0
        ndvi = 0.45 + (moisture / 200)
        return round(min(0.9, ndvi), 2)
