"""
database.py  -  VAYU  |  Air Quality Intelligence
Loads the Delhi AQI 2025 CSV (wide format: Day x Month) into SQLite
as a clean long-format table: date | aqi | month | day_of_month | month_num | category
"""

import sqlite3
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "data", "AQI_daily_2025_Delhi.csv")
DB_PATH  = os.path.join(BASE_DIR, "data", "telemetry.db")

MONTHS = ["January","February","March","April","May","June",
          "July","August","September","October","November","December"]


def _parse_csv() -> pd.DataFrame:
    """Parse wide-format CSV to long-format DataFrame."""
    raw = pd.read_csv(CSV_PATH)

    # Keep only rows where Day is an integer (1-31)
    raw = raw[pd.to_numeric(raw["Day"], errors="coerce").notna()].copy()
    raw["Day"] = raw["Day"].astype(int)

    months_present = [m for m in MONTHS if m in raw.columns]

    rows = []
    for _, row in raw.iterrows():
        day = int(row["Day"])
        for month in months_present:
            aqi = row[month]
            if pd.notna(aqi):
                month_num = MONTHS.index(month) + 1
                try:
                    date = pd.Timestamp(year=2025, month=month_num, day=day)
                    rows.append({
                        "date"        : date.strftime("%Y-%m-%d"),
                        "day_of_month": day,
                        "month"       : month,
                        "month_num"   : month_num,
                        "aqi"         : float(aqi)
                    })
                except ValueError:
                    pass  # skip invalid dates like Feb 30

    return pd.DataFrame(rows)


def get_aqi_category(aqi: float) -> str:
    if aqi <= 50:  return "Good"
    if aqi <= 100: return "Satisfactory"
    if aqi <= 200: return "Moderate"
    if aqi <= 300: return "Poor"
    if aqi <= 400: return "Very Poor"
    return "Severe"


def init_db():
    """Create SQLite DB from CSV only if table is empty or missing."""
    df = _parse_csv()
    df["category"] = df["aqi"].apply(get_aqi_category)
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()

    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='aqi_daily'")
    table_exists = cur.fetchone() is not None

    if table_exists:
        cur.execute("SELECT COUNT(*) FROM aqi_daily")
        count = cur.fetchone()[0]
    else:
        count = 0

    if not table_exists or count == 0:
        df.to_sql("aqi_daily", conn, if_exists="replace", index=False)
        print(f"[DB] Loaded {len(df)} records into {DB_PATH}")
    else:
        print(f"[DB] Table exists with {count} records -- skipping CSV reload")

    conn.close()


def load_df() -> pd.DataFrame:
    """Return full AQI DataFrame, initialising DB if needed."""
    if not os.path.exists(DB_PATH):
        init_db()
    conn = sqlite3.connect(DB_PATH)
    df   = pd.read_sql("SELECT * FROM aqi_daily ORDER BY date", conn)
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    return df


if __name__ == "__main__":
    init_db()
    df = load_df()
    print(df.head(10).to_string())