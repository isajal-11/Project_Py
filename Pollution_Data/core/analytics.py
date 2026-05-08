"""
analytics.py  -  VAYU  |  Air Quality Intelligence
Core intelligence layer:
  - Spike detection  (Z-score based)
  - 7-day rolling trend
  - High-risk day prediction
  - Monthly summary stats
  - Category distribution
  - 7-day forecast (EWM)
  - Backtest
  - Safe hours finder
  - PM2.5 exposure calculator
  - School closure calendar
"""

import numpy as np
import pandas as pd
from core.database import load_df, get_aqi_category


SPIKE_Z_THRESHOLD = 1.5
HIGH_RISK_AQI     = 300
ROLLING_WINDOW    = 7

FORECAST_DAYS  = 7
WHO_PM25_24H   = 15.0
AQI_TO_PM25    = 0.556
SCHOOL_ADVISORY  = 300
SCHOOL_MANDATORY = 400


def load_enriched() -> pd.DataFrame:
    """Load data and attach all analytics columns."""
    df = load_df().copy()
    df = df.sort_values("date").reset_index(drop=True)

    df["rolling_mean"] = df["aqi"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    df["rolling_std"]  = df["aqi"].rolling(ROLLING_WINDOW, min_periods=1).std().fillna(0)

    mean_all  = df["aqi"].mean()
    std_all   = df["aqi"].std()
    df["z_score"]  = (df["aqi"] - mean_all) / (std_all if std_all > 0 else 1)
    df["is_spike"] = df["z_score"] >= SPIKE_Z_THRESHOLD

    def trend_label(series):
        if len(series) < 2: return "Stable"
        slope = np.polyfit(range(len(series)), series, 1)[0]
        if slope > 5:  return "Rising"
        if slope < -5: return "Falling"
        return "Stable"

    df["trend"] = [
        trend_label(df["aqi"].iloc[max(0, i - ROLLING_WINDOW + 1): i + 1].values)
        for i in range(len(df))
    ]

    df["predicted_next"] = df["aqi"].ewm(span=3).mean().shift(1)
    df["high_risk"]      = df["aqi"] >= HIGH_RISK_AQI

    return df


def get_spikes(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["is_spike"]].copy()


def get_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    grp = df.groupby("month")["aqi"].agg(
        mean="mean", max="max", min="min", std="std",
        spike_days=lambda x: (x >= HIGH_RISK_AQI).sum()
    ).reset_index()
    month_order = ["January","February","March","April","May","June",
                   "July","August","September","October","November","December"]
    grp["sort_key"] = grp["month"].apply(
        lambda m: month_order.index(m) if m in month_order else 99)
    grp = grp.sort_values("sort_key").drop(columns="sort_key").reset_index(drop=True)
    return grp


def get_category_counts(df: pd.DataFrame) -> pd.Series:
    order  = ["Good","Satisfactory","Moderate","Poor","Very Poor","Severe"]
    counts = df["category"].value_counts().reindex(order).fillna(0)
    return counts


def get_risk_summary(df: pd.DataFrame) -> dict:
    total     = len(df)
    high_risk = df["high_risk"].sum()
    spikes    = df["is_spike"].sum()
    worst_day = df.loc[df["aqi"].idxmax()]
    best_day  = df.loc[df["aqi"].idxmin()]
    avg_aqi   = df["aqi"].mean()

    return {
        "total_days"    : total,
        "high_risk_days": int(high_risk),
        "spike_events"  : int(spikes),
        "avg_aqi"       : round(avg_aqi, 1),
        "worst_day"     : worst_day["date"].strftime("%d %b") if hasattr(worst_day["date"], "strftime") else str(worst_day["date"]),
        "worst_aqi"     : round(worst_day["aqi"], 1),
        "best_day"      : best_day["date"].strftime("%d %b") if hasattr(best_day["date"], "strftime") else str(best_day["date"]),
        "best_aqi"      : round(best_day["aqi"], 1),
        "overall_cat"   : get_aqi_category(avg_aqi),
    }


def get_forecast(df: pd.DataFrame, days: int = FORECAST_DAYS) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    series = df["aqi"].values.astype(float)
    alpha  = 2 / (7 + 1)
    ewm_val = series[-1]
    for v in series[-14:]:
        ewm_val = alpha * v + (1 - alpha) * ewm_val

    vol       = float(np.std(series[-30:]) if len(series) >= 30 else np.std(series))
    last_date = pd.Timestamp(df["date"].iloc[-1])
    long_mean = float(np.mean(series[-60:]) if len(series) >= 60 else np.mean(series))

    rows = []
    for i in range(1, days + 1):
        fc_date = last_date + pd.Timedelta(days=i)
        ewm_val = 0.85 * ewm_val + 0.15 * long_mean
        spread  = vol * (0.8 + 0.17 * i)
        rows.append({
            "date"      : fc_date,
            "forecast"  : round(max(0, ewm_val), 1),
            "lower_band": round(max(0, ewm_val - spread), 1),
            "upper_band": round(ewm_val + spread, 1),
            "category"  : get_aqi_category(ewm_val),
        })

    return pd.DataFrame(rows)


def get_backtest(df: pd.DataFrame, hold_out: int = 7) -> dict:
    if len(df) < hold_out + 14:
        return {"mae": None, "rmse": None, "dates": [], "actual": [], "predicted": []}

    train = df.iloc[:-hold_out]
    test  = df.iloc[-hold_out:]
    fc_df = get_forecast(train, days=hold_out)

    actual    = test["aqi"].values
    predicted = fc_df["forecast"].values[:len(actual)]
    mae  = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    return {
        "mae"      : round(mae, 1),
        "rmse"     : round(rmse, 1),
        "dates"    : test["date"].tolist(),
        "actual"   : actual.tolist(),
        "predicted": predicted.tolist(),
    }


def get_safe_hours(avg_aqi: float, safe_threshold: float = 100.0) -> dict:
    weights = np.array([
        0.70, 0.65, 0.62, 0.60, 0.63, 0.72,
        0.85, 1.05, 1.20, 1.10, 1.00, 0.95,
        0.98, 1.02, 1.05, 1.08, 1.15, 1.25,
        1.20, 1.10, 1.00, 0.90, 0.82, 0.75,
    ])
    hourly = np.round(avg_aqi * weights, 1).tolist()

    safe_windows = []
    start = None
    for h, val in enumerate(hourly):
        if val <= safe_threshold:
            if start is None: start = h
        else:
            if start is not None:
                safe_windows.append((start, h - 1))
                start = None
    if start is not None:
        safe_windows.append((start, 23))

    return {
        "hourly_aqi"  : hourly,
        "safe_windows": safe_windows,
        "best_hour"   : int(np.argmin(hourly)),
        "threshold"   : safe_threshold,
    }


def calc_exposure(df: pd.DataFrame, outdoor_mins: int = 60) -> dict:
    avg_aqi    = round(float(df["aqi"].mean()), 1)
    avg_pm25   = round(avg_aqi * AQI_TO_PM25, 1)
    indoor_min = 1440 - outdoor_mins
    effective  = round(
        (avg_pm25 * outdoor_mins + avg_pm25 * 0.5 * indoor_min) / 1440, 1)
    excess     = round(effective / WHO_PM25_24H, 2) if WHO_PM25_24H else 0

    if excess <= 1.0:   risk = "Within Safe Limits"
    elif excess <= 2.5: risk = "Moderately Elevated"
    elif excess <= 5.0: risk = "Significantly Elevated"
    else:               risk = "Severely Elevated"

    return {
        "outdoor_mins"        : outdoor_mins,
        "avg_aqi"             : avg_aqi,
        "avg_pm25_ugm3"       : avg_pm25,
        "effective_daily_pm25": effective,
        "who_24h_limit"       : WHO_PM25_24H,
        "excess_ratio"        : excess,
        "risk_tier"           : risk,
        "days_analyzed"       : len(df),
    }


def get_school_closure_days(df: pd.DataFrame) -> dict:
    mandatory = df[df["aqi"] >= SCHOOL_MANDATORY]["date"].dt.strftime("%d %b").tolist()
    advisory  = df[(df["aqi"] >= SCHOOL_ADVISORY) &
                   (df["aqi"] <  SCHOOL_MANDATORY)]["date"].dt.strftime("%d %b").tolist()
    open_days = df[df["aqi"] <  SCHOOL_ADVISORY]["date"].dt.strftime("%d %b").tolist()
    total     = len(df)
    closed    = len(mandatory) + len(advisory)
    rate      = round(100 * closed / total, 1) if total else 0.0

    return {
        "mandatory_closure": mandatory,
        "advisory_closure" : advisory,
        "open_days"        : open_days,
        "safe_days_count"  : len(open_days),
        "closure_rate_pct" : rate,
    }


if __name__ == "__main__":
    df = load_enriched()
    print(get_risk_summary(df))
    print(get_monthly_summary(df))