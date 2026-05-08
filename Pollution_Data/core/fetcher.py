"""
fetcher.py  -  Live AQI fetcher for Delhi via WAQI API
Place this file in:  pollution_intel/core/fetcher.py
Called automatically from main.py on every startup.
"""

import requests
import sqlite3
import os
from datetime import date, datetime

WAQI_TOKEN    = "5b6034d3d84afa1485f8d6f4bda7fd2db0d432e2"
DELHI_STATION = "delhi"
API_URL       = f"https://api.waqi.info/feed/{DELHI_STATION}/?token={WAQI_TOKEN}"

DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "telemetry.db")

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]

# Module-level cache hai
_latest_pollutants: dict | None = None


def fetch_today_aqi() -> dict | None:
    """Call WAQI API and return today's AQI record, or None on failure."""
    global _latest_pollutants

    try:
        resp = requests.get(API_URL, timeout=8)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "ok":
            print(f"[Fetcher] WAQI API error: {data.get('data', 'unknown')}")
            return None

        d        = data["data"]
        aqi_val  = d.get("aqi")
        obs_time = d.get("time", {}).get("s", str(date.today()))[:10]

        if not isinstance(aqi_val, (int, float)):
            print("[Fetcher] AQI value unavailable right now.")
            return None

        dt         = datetime.strptime(obs_time, "%Y-%m-%d")
        month_num  = dt.month
        month_name = MONTHS[month_num - 1]
        aqi_f      = float(aqi_val)

        if aqi_f <= 50:    cat = "Good"
        elif aqi_f <= 100: cat = "Satisfactory"
        elif aqi_f <= 200: cat = "Moderate"
        elif aqi_f <= 300: cat = "Poor"
        elif aqi_f <= 400: cat = "Very Poor"
        else:              cat = "Severe"

        iaqi = d.get("iaqi", {})
        pollutants = {
            "pm25": _safe_val(iaqi.get("pm25")),
            "pm10": _safe_val(iaqi.get("pm10")),
            "no2" : _safe_val(iaqi.get("no2")),
            "o3"  : _safe_val(iaqi.get("o3")),
            "co"  : _safe_val(iaqi.get("co")),
            "so2" : _safe_val(iaqi.get("so2")),
        }
        # Store in module cache so get_latest_pollutants() can return them
        _latest_pollutants = {k: v for k, v in pollutants.items() if v is not None}

        return {
            "date"        : obs_time,
            "aqi"         : aqi_f,
            "month"       : month_name,
            "day_of_month": dt.day,
            "month_num"   : month_num,
            "category"    : cat,
            "city"        : d.get("city", {}).get("name", "Delhi"),
            "station"     : d.get("dominentpol", "pm25"),
            "pollutants"  : pollutants,
        }

    except requests.exceptions.ConnectionError:
        print("[Fetcher] No internet connection -- skipping live fetch.")
        return None
    except requests.exceptions.Timeout:
        print("[Fetcher] WAQI API timed out -- skipping live fetch.")
        return None
    except Exception as e:
        print(f"[Fetcher] Unexpected error: {e}")
        return None


def _safe_val(block) -> float | None:
    """Extract numeric value from a WAQI iaqi sub-block like {'v': 42.0}."""
    if block is None:
        return None
    val = block.get("v") if isinstance(block, dict) else block
    return float(val) if isinstance(val, (int, float)) else None


def get_latest_pollutants() -> dict:
    """
    Return the most recently fetched pollutant readings as a flat dict:
        {"pm25": 87.0, "pm10": 112.0, "no2": 34.0, "o3": 55.0, "co": 6.0, "so2": 12.0}

    Keys with unavailable data are omitted.
    Returns an empty dict if fetch_and_update() has not yet run this session.
    Used by app.py for the sidebar summary and Pollutant Breakdown page.
    """
    return _latest_pollutants or {}


def save_to_db(record: dict) -> bool:
    """Insert today's AQI into DB if not already present."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cur  = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM aqi_daily WHERE date = ?",
                    (record["date"],))
        if cur.fetchone()[0] > 0:
            print(f"[Fetcher] {record['date']} already in database -- skipping.")
            conn.close()
            return False

        cur.execute(
            "INSERT INTO aqi_daily "
            "(date, aqi, month, day_of_month, month_num, category) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (record["date"], record["aqi"], record["month"],
             record["day_of_month"], record["month_num"], record["category"])
        )
        conn.commit()
        conn.close()
        print(f"[Fetcher] OK Saved live AQI for {record['date']}: {record['aqi']}")
        return True

    except sqlite3.OperationalError as e:
        print(f"[Fetcher] DB error: {e}")
        return False


def fetch_and_update():
    """Fetch today's AQI and save to DB. Called on every app launch."""
    print("[Fetcher] Checking for live Delhi AQI...")
    record = fetch_today_aqi()
    if record:
        save_to_db(record)
        return record
    else:
        print("[Fetcher] Using existing database only.")
        return None


if __name__ == "__main__":
    result = fetch_and_update()
    if result:
        print(f"  Date     : {result['date']}")
        print(f"  AQI      : {result['aqi']}")
        print(f"  City     : {result['city']}")
        print(f"  Pollutants: {result.get('pollutants', {})}")