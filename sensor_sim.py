import os
import random
import time
from urllib.parse import urlparse
import requests
from dotenv import load_dotenv

DEFAULT_API_URL = "http://127.0.0.1:5000/api/sensor/upload"
DEFAULT_SYNC_URL = "http://127.0.0.1:5000/api/farms/active"
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_MAX_FARM_ID = 2**63 - 1


def validate_endpoint_url(url):
    """Requires HTTPS for non-loopback hosts and rejects embedded credentials."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Endpoint URL must be a non-empty string")
    parsed = urlparse(url)
    # Validate port range / syntax if specified
    _ = parsed.port
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Endpoint URL must not contain embedded credentials")
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    if not hostname or scheme not in ("http", "https"):
        raise ValueError("Endpoint URL must be a valid http(s) URL with a hostname")
    if scheme != "https" and hostname not in _LOOPBACK_HOSTS:
        raise ValueError("Non-loopback endpoint URLs must use https://")
    return url


def validate_active_ids(raw):
    """Accepts only a list of positive non-bool 64-bit signed ints."""
    if not isinstance(raw, list):
        raise ValueError("Expected list of farm IDs from sync endpoint")
    result = []
    seen = set()
    for item in raw:
        if not isinstance(item, int) or isinstance(item, bool) or not (1 <= item <= _MAX_FARM_ID):
            raise ValueError("Invalid farm ID in sync response")
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def prune_farm_states(farm_states, active_ids):
    """Removes state entries for farms no longer returned by the sync endpoint."""
    active_set = set(active_ids)
    for stale_id in list(farm_states.keys()):
        if stale_id not in active_set:
            del farm_states[stale_id]


def _reject_redirect(resp, label):
    if 300 <= resp.status_code < 400:
        raise ValueError(f"Unexpected redirect ({resp.status_code}) from {label}")


def run_cycle(session, api_url, sync_url, headers, farm_states, timeout=5):
    """Executes one sync + simulated telemetry upload cycle using the given session."""
    try:
        sync_resp = session.get(sync_url, headers=headers, timeout=timeout, allow_redirects=False)
        _reject_redirect(sync_resp, "sync endpoint")
        sync_resp.raise_for_status()
        active_ids = validate_active_ids(sync_resp.json())
    except ValueError as e:
        print(f"Sync failed: {e}")
        return False
    except requests.RequestException as e:
        print(f"Sync failed: {type(e).__name__}")
        return False

    prune_farm_states(farm_states, active_ids)

    for f_id in active_ids:
        if f_id not in farm_states:
            farm_states[f_id] = {
                "moisture": random.uniform(40.0, 60.0),
                "ndvi": random.uniform(0.55, 0.70),
            }
            print(f"Simulated sensor initialized for Farm ID: {f_id}")

    for f_id in active_ids:
        state = farm_states[f_id]

        state["moisture"] += random.uniform(-1.5, 1.0)
        state["moisture"] = max(10.0, min(90.0, state["moisture"]))
        state["ndvi"] += random.uniform(-0.01, 0.01)
        state["ndvi"] = max(0.1, min(0.9, state["ndvi"]))

        payload = {
            "farm_id": f_id,
            "moisture": round(state["moisture"], 1),
            "ndvi": round(state["ndvi"], 3),
        }

        try:
            resp = session.post(api_url, json=payload, headers=headers, timeout=timeout, allow_redirects=False)
            _reject_redirect(resp, "upload endpoint")
            resp.raise_for_status()
            print(f"Farm {f_id} Simulated | Moisture: {payload['moisture']}% | NDVI: {payload['ndvi']}")
        except ValueError as e:
            print(f"Upload failed for Farm {f_id}: {e}")
        except requests.RequestException as e:
            print(f"Upload failed for Farm {f_id}: {type(e).__name__}")

    return True


def main():
    load_dotenv()

    api_url = validate_endpoint_url(os.getenv("SENSOR_API_URL", DEFAULT_API_URL))
    sync_url = validate_endpoint_url(os.getenv("SENSOR_SYNC_URL", DEFAULT_SYNC_URL))
    sensor_api_key = os.getenv("SENSOR_API_KEY")

    if not sensor_api_key:
        raise SystemExit("ERROR: SENSOR_API_KEY must be set in .env before running sensor_sim.py")

    headers = {"X-Sensor-Token": sensor_api_key}
    farm_states = {}

    print("Starting Simulated IoT Telemetry Producer...")
    print("Listening for registered farms...\n")

    with requests.Session() as session:
        while True:
            run_cycle(session, api_url, sync_url, headers, farm_states)
            print("--- Waiting 5 seconds ---")
            time.sleep(5)


if __name__ == "__main__":
    main()
