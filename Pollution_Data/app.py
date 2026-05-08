"""
app.py  -  VAYU  |  Air Quality Intelligence  |  Delhi
Streamlit web dashboard.
Run with:  python -m streamlit run app.py
Designed by Sajal
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

from core.database import init_db, load_df as _load_raw
from core.fetcher import fetch_and_update, get_latest_pollutants
from core.analytics import (
    load_enriched, get_monthly_summary, get_category_counts,
    get_risk_summary, get_safe_hours, get_forecast, get_backtest,
    HIGH_RISK_AQI
)


st.set_page_config(
    page_title="VAYU | Air Quality Intelligence",
    page_icon="💨",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DIARY_PATH = os.path.join(BASE_DIR, "data", "diary.json")


COLORS = {
    "Good": "#22c55e", "Satisfactory": "#84cc16",
    "Moderate": "#eab308", "Poor": "#f97316",
    "Very Poor": "#ef4444", "Severe": "#9333ea",
}

def aqi_color(aqi):
    if aqi <= 50:  return "#22c55e"
    if aqi <= 100: return "#84cc16"
    if aqi <= 200: return "#eab308"
    if aqi <= 300: return "#f97316"
    if aqi <= 400: return "#ef4444"
    return "#9333ea"

st.markdown("""
<style>
    .stApp { background-color: #0d0f14; color: #e8eaf0; }
    .main .block-container { padding-top: 1rem; padding-bottom: 1rem; }
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="metric-container"] {
        background: #13161e; border: 1px solid #1e2230;
        border-radius: 12px; padding: 16px;
    }
    [data-testid="metric-container"] label { color: #6b7280 !important; font-size: 0.8rem !important; }
    [data-testid="metric-container"] [data-testid="metric-value"] {
        color: #e8eaf0 !important; font-size: 1.8rem !important; font-weight: bold !important;
    }
    .vayu-header {
        font-family: monospace; font-size: 2.2rem; font-weight: bold;
        color: #38bdf8; text-align: center; letter-spacing: 0.3em; margin-bottom: 0;
    }
    .vayu-sub {
        font-family: monospace; font-size: 0.85rem; color: #6b7280;
        text-align: center; margin-top: 0.2rem; margin-bottom: 1.5rem;
    }
    .advisory-card {
        background: #13161e; border-radius: 10px; padding: 14px 16px;
        margin-bottom: 10px; border-left: 3px solid;
    }
    .advisory-label { font-size: 0.72rem; font-weight: bold; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
    .advisory-text { font-size: 0.88rem; color: #e8eaf0; margin: 0; }
    .section-title {
        font-size: 0.78rem; font-weight: bold; color: #6b7280;
        text-transform: uppercase; letter-spacing: 0.12em;
        border-bottom: 1px solid #1e2230; padding-bottom: 6px;
        margin-bottom: 12px; margin-top: 8px;
    }
    .diary-entry {
        background: #13161e; border-radius: 8px; padding: 10px 14px;
        margin-bottom: 8px; border-left: 3px solid;
    }
    .tip-card {
        background: #13161e; border-radius: 8px; padding: 10px 14px;
        margin-bottom: 8px; border: 1px solid #1e2230; font-size: 0.88rem; color: #e8eaf0;
    }
    .pollutant-card {
        background: #13161e; border-radius: 10px; padding: 14px;
        text-align: center; border: 1px solid #1e2230; margin-bottom: 8px;
    }
    .signature {
        text-align: right; font-family: monospace; font-style: italic;
        color: #f97316; font-size: 0.82rem; font-weight: bold; margin-top: 2rem;
    }
    [data-testid="stSidebar"] { background-color: #0d0f14 !important; border-right: 1px solid #1e2230; min-width: 280px !important; }
    [data-testid="stSidebar"] * { color: #e8eaf0; }
    [data-testid="stSidebarCollapsedControl"] { display: none !important; }
    [data-testid="collapsedControl"] { display: none !important; }
    section[data-testid="stSidebar"] { transform: none !important; width: 280px !important; }
    button[kind="header"] { display: none !important; }
    .stTabs [data-baseweb="tab-list"] { background-color: #13161e; border-radius: 10px; padding: 4px; }
    .stTabs [data-baseweb="tab"] { color: #6b7280; border-radius: 8px; }
    .stTabs [aria-selected="true"] { background-color: #1e2230; color: #38bdf8; }
</style>
""", unsafe_allow_html=True)

def load_diary():
    if os.path.exists(DIARY_PATH):
        with open(DIARY_PATH, "r") as f:
            return json.load(f)
    return []

def save_diary(entries):
    os.makedirs(os.path.dirname(DIARY_PATH), exist_ok=True)
    with open(DIARY_PATH, "w") as f:
        json.dump(entries, f, indent=2)

def get_health_advice(aqi):
    if aqi <= 50:
        return {"outdoor":"Safe for all activities including intense exercise.",
                "mask":"No mask needed.",
                "windows":"Open windows freely.",
                "children":"Safe all day outdoors.", "color":"#22c55e"}
    elif aqi <= 100:
        return {"outdoor":"Fine for most. Sensitive groups limit long runs.",
                "mask":"No mask needed for most people.",
                "windows":"Windows can stay open.",
                "children":"Safe to play outside.", "color":"#84cc16"}
    elif aqi <= 200:
        return {"outdoor":"Avoid intense exercise. Short walks ok.",
                "mask":"Mask if outside over 30 min.",
                "windows":"Close windows 11am to 6pm.",
                "children":"Morning play only, before 9am.", "color":"#eab308"}
    elif aqi <= 300:
        return {"outdoor":"Only essential trips outside.",
                "mask":"N95 strongly recommended.",
                "windows":"Keep all windows closed.",
                "children":"No outdoor play.", "color":"#f97316"}
    elif aqi <= 400:
        return {"outdoor":"Stay indoors. Work from home if possible.",
                "mask":"N95 mandatory outdoors.",
                "windows":"Seal windows. Purifier on high.",
                "children":"No outdoor activity.", "color":"#ef4444"}
    else:
        return {"outdoor":"Do NOT go outside.",
                "mask":"N95 plus goggles for emergency exit.",
                "windows":"Seal all openings.",
                "children":"School should be closed.", "color":"#9333ea"}

@st.cache_data(ttl=3600)
def load_all_data():
    init_db()
    raw_df = _load_raw()
    raw_df["date"]     = pd.to_datetime(raw_df["date"])
    raw_df["date_str"] = raw_df["date"].astype(str).str[:10]
    hist_df     = load_enriched()
    live_log_df = raw_df[raw_df["date"] >= pd.Timestamp("2025-04-01")].copy()
    today_s     = pd.Timestamp.now().strftime("%Y-%m-%d")
    today_row   = raw_df[raw_df["date_str"] == today_s]
    if not today_row.empty:
        today_aqi = float(today_row["aqi"].values[0])
        today_cat = str(today_row["category"].values[0])
    else:
        latest    = raw_df.sort_values("date").iloc[-1]
        today_aqi = float(latest["aqi"])
        today_cat = str(latest["category"])
    return raw_df, hist_df, live_log_df, today_aqi, today_cat

def make_speedometer(aqi, category):
    col = aqi_color(aqi)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=aqi,
        number={"font": {"size": 52, "color": col, "family": "monospace"}},
        gauge={
            "axis": {"range": [0, 500],
                     "tickvals": [0, 50, 100, 200, 300, 400, 500],
                     "tickcolor": "#6b7280",
                     "tickfont": {"size": 10, "color": "#6b7280"}},
            "bar": {"color": col, "thickness": 0.25},
            "bgcolor": "#13161e",
            "bordercolor": "#1e2230",
            "steps": [
                {"range": [0,   50],  "color": "rgba(34,197,94,0.13)"},
                {"range": [50,  100], "color": "rgba(132,204,22,0.13)"},
                {"range": [100, 200], "color": "rgba(234,179,8,0.13)"},
                {"range": [200, 300], "color": "rgba(249,115,22,0.13)"},
                {"range": [300, 400], "color": "rgba(239,68,68,0.13)"},
                {"range": [400, 500], "color": "rgba(147,51,234,0.13)"},
            ],
            "threshold": {"line": {"color": col, "width": 4},
                          "thickness": 0.8, "value": aqi}
        },
        title={"text": f"<b>{category.upper()}</b><br>"
                       f"<span style='font-size:0.8em;color:#6b7280'>Source: WAQI / Delhi</span>",
               "font": {"size": 14, "color": col}}
    ))
    fig.update_layout(height=260, margin=dict(t=40, b=10, l=20, r=20),
                      paper_bgcolor="#0d0f14", font={"color": "#e8eaf0"})
    return fig


def make_pollutant_radar(pollutants: dict):
    """Radar chart of today's pollutant readings."""
    # WHO / Indian standard max reference values for normalization
    refs = {"pm25": 60, "pm10": 100, "no2": 80, "o3": 100, "co": 10, "so2": 80}
    labels_map = {"pm25": "PM2.5", "pm10": "PM10",
                  "no2": "NO2", "o3": "O3", "co": "CO", "so2": "SO2"}

    available = {k: v for k, v in pollutants.items()
                 if k in refs and v is not None}

    if not available:
        return None

    keys   = list(available.keys())
    values = [min((available[k] / refs[k]) * 100, 150) for k in keys]
    labels = [labels_map[k] for k in keys]
    raw_v  = [available[k] for k in keys]

    # Close the radar
    labels_c = labels + [labels[0]]
    values_c = values + [values[0]]
    raw_c    = raw_v  + [raw_v[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_c, theta=labels_c,
        fill="toself",
        fillcolor="rgba(56,189,248,0.15)",
        line=dict(color="#38bdf8", width=2),
        hovertemplate="<b>%{theta}</b><br>%{customdata} µg/m³<extra></extra>",
        customdata=raw_c,
        name="Today"
    ))
    # Safe zone reference circle at 100%
    fig.add_trace(go.Scatterpolar(
        r=[100] * (len(labels) + 1), theta=labels_c,
        mode="lines",
        line=dict(color="#22c55e", width=1.5, dash="dash"),
        name="Safe limit",
        hoverinfo="skip"
    ))
    fig.update_layout(
        polar=dict(
            bgcolor="#13161e",
            radialaxis=dict(visible=True, range=[0, 150],
                            gridcolor="#1e2230", color="#6b7280",
                            tickfont=dict(size=8)),
            angularaxis=dict(gridcolor="#1e2230", color="#e8eaf0",
                             tickfont=dict(size=11, color="#e8eaf0"))
        ),
        showlegend=True,
        legend=dict(font=dict(color="#e8eaf0"), bgcolor="rgba(0,0,0,0)"),
        paper_bgcolor="#0d0f14",
        height=320,
        margin=dict(t=30, b=30, l=40, r=40),
        title=dict(text="Pollutant Breakdown (% of safe limit)",
                   font=dict(color="#6b7280", size=11), x=0.5)
    )
    return fig


def make_timeline(hist_df):
    fig = go.Figure()
    for i in range(len(hist_df)-1):
        col = aqi_color(hist_df["aqi"].iloc[i])
        fig.add_trace(go.Scatter(
            x=[hist_df["date"].iloc[i], hist_df["date"].iloc[i+1]],
            y=[hist_df["aqi"].iloc[i], hist_df["aqi"].iloc[i+1]],
            mode="lines", line=dict(color=col, width=2),
            showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=hist_df["date"], y=hist_df["rolling_mean"],
        mode="lines", name="7-day avg",
        line=dict(color="#38bdf8", width=1.5, dash="dash"), opacity=0.8))
    spikes = hist_df[hist_df["is_spike"]]
    fig.add_trace(go.Scatter(
        x=spikes["date"], y=spikes["aqi"], mode="markers", name="Spike",
        marker=dict(color="#f97316", size=8, symbol="triangle-up"),
        hovertemplate="<b>%{x|%d %b}</b><br>AQI: %{y}<extra>Spike</extra>"))
    fig.add_trace(go.Scatter(
        x=hist_df["date"], y=hist_df["aqi"], mode="lines",
        line=dict(color="rgba(0,0,0,0)", width=0),
        hovertemplate="<b>%{x|%d %b %Y}</b><br>AQI: %{y}<br>Category: %{customdata[0]}<br>Trend: %{customdata[1]}<extra></extra>",
        customdata=hist_df[["category","trend"]].values, showlegend=False))
    fig.add_hline(y=300, line_dash="dot", line_color="#ef4444",
                  annotation_text="Very Poor", annotation_font_color="#ef4444")
    fig.add_hline(y=200, line_dash="dot", line_color="#eab308",
                  annotation_text="Moderate", annotation_font_color="#eab308")
    fig.update_layout(
        height=280, paper_bgcolor="#0d0f14", plot_bgcolor="#13161e",
        margin=dict(t=20, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    bgcolor="rgba(0,0,0,0)", font=dict(color="#e8eaf0")),
        xaxis=dict(gridcolor="#1e2230", color="#6b7280"),
        yaxis=dict(gridcolor="#1e2230", color="#6b7280"),
        hovermode="x unified")
    return fig


def make_safe_hours(today_aqi):
    sh = get_safe_hours(today_aqi, safe_threshold=100.0)
    hours  = [f"{h}:00" for h in range(24)]
    hourly = sh["hourly_aqi"]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=hours, y=hourly,
        marker_color=[aqi_color(v) for v in hourly], opacity=0.9,
        hovertemplate="<b>%{x}</b><br>Est. AQI: %{y}<extra></extra>"))
    fig.add_hline(y=100, line_dash="dash", line_color="#22c55e",
                  annotation_text="Safe limit (100)",
                  annotation_font_color="#22c55e")
    for (s, e) in sh["safe_windows"]:
        fig.add_vrect(x0=s-0.5, x1=e+0.5, fillcolor="#22c55e",
                      opacity=0.08, layer="below", line_width=0)
    best_h = sh["best_hour"]
    fig.add_annotation(x=f"{best_h}:00", y=hourly[best_h],
                       text=f"Best: {best_h}:00",
                       showarrow=True, arrowhead=2, arrowcolor="#22c55e",
                       font=dict(color="#22c55e", size=11), ay=-40)
    fig.update_layout(
        height=280, paper_bgcolor="#0d0f14", plot_bgcolor="#13161e",
        margin=dict(t=20, b=40, l=40, r=20),
        xaxis=dict(gridcolor="#1e2230", color="#6b7280", tickangle=45),
        yaxis=dict(gridcolor="#1e2230", color="#6b7280", title="Est. AQI"),
        showlegend=False)
    return fig, sh


def make_daily_log(live_log_df):
    if live_log_df.empty:
        return None
    log = live_log_df.copy().sort_values("date").tail(30)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=log["date"], y=log["aqi"],
        marker_color=[aqi_color(v) for v in log["aqi"].values], opacity=0.9,
        hovertemplate="<b>%{x|%d %b %Y}</b><br>AQI: %{y}<extra></extra>"))
    if len(log) > 2:
        z = np.polyfit(range(len(log)), log["aqi"].values, 1)
        p = np.poly1d(z)
        tcol = "#ef4444" if z[0] > 0 else "#22c55e"
        tlbl = "Worsening" if z[0] > 0 else "Improving"
        fig.add_trace(go.Scatter(
            x=log["date"], y=p(range(len(log))),
            mode="lines", name=f"Trend: {tlbl}",
            line=dict(color=tcol, width=2, dash="dash"), opacity=0.85))
    fig.update_layout(
        height=280, paper_bgcolor="#0d0f14", plot_bgcolor="#13161e",
        margin=dict(t=20, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    bgcolor="rgba(0,0,0,0)", font=dict(color="#e8eaf0")),
        xaxis=dict(gridcolor="#1e2230", color="#6b7280"),
        yaxis=dict(gridcolor="#1e2230", color="#6b7280", title="AQI"),
        hovermode="x")
    return fig


def make_forecast_chart(hist_df):
    fc_df = get_forecast(hist_df, days=7)
    if fc_df.empty: return None
    recent = hist_df.tail(30)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent["date"], y=recent["aqi"], mode="lines", name="Historical",
        line=dict(color="#38bdf8", width=2),
        hovertemplate="<b>%{x|%d %b}</b><br>AQI: %{y}<extra>Historical</extra>"))
    fig.add_trace(go.Scatter(
        x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
        y=pd.concat([fc_df["upper_band"], fc_df["lower_band"][::-1]]),
        fill="toself", fillcolor="rgba(56,189,248,0.12)",
        line=dict(color="rgba(0,0,0,0)"),
        name="Confidence band", hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=fc_df["date"], y=fc_df["forecast"],
        mode="lines+markers", name="Forecast",
        line=dict(color="#f97316", width=2.5, dash="dash"),
        marker=dict(size=7, color=[aqi_color(v) for v in fc_df["forecast"]]),
        hovertemplate="<b>%{x|%d %b}</b><br>Forecast: %{y}<extra></extra>"))
    fig.update_layout(
        height=280, paper_bgcolor="#0d0f14", plot_bgcolor="#13161e",
        margin=dict(t=20, b=20, l=40, r=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    bgcolor="rgba(0,0,0,0)", font=dict(color="#e8eaf0")),
        xaxis=dict(gridcolor="#1e2230", color="#6b7280"),
        yaxis=dict(gridcolor="#1e2230", color="#6b7280", title="AQI"))
    return fig


def make_monthly_bar(monthly):
    fig = go.Figure(go.Bar(
        x=[m[:3] for m in monthly["month"]], y=monthly["mean"],
        marker_color=[aqi_color(v) for v in monthly["mean"]],
        text=[f"{v:.0f}" for v in monthly["mean"]],
        textposition="outside", textfont=dict(color="#e8eaf0", size=12),
        hovertemplate="<b>%{x}</b><br>Avg AQI: %{y:.1f}<extra></extra>"))
    fig.update_layout(
        height=250, paper_bgcolor="#0d0f14", plot_bgcolor="#13161e",
        margin=dict(t=20, b=20, l=40, r=20),
        xaxis=dict(gridcolor="#1e2230", color="#6b7280"),
        yaxis=dict(gridcolor="#1e2230", color="#6b7280", title="Avg AQI"),
        showlegend=False)
    return fig


def make_donut(counts):
    labels = [k for k, v in counts.items() if v > 0]
    values = [v for k, v in counts.items() if v > 0]
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        marker=dict(colors=[COLORS[l] for l in labels],
                    line=dict(color="#0d0f14", width=2)),
        hole=0.55,
        hovertemplate="<b>%{label}</b><br>%{value} days (%{percent})<extra></extra>",
        textfont=dict(color="#e8eaf0")))
    fig.update_layout(
        height=250, paper_bgcolor="#0d0f14",
        margin=dict(t=10, b=10, l=10, r=10),
        legend=dict(font=dict(color="#e8eaf0"), bgcolor="rgba(0,0,0,0)"),
        annotations=[dict(text=f"<b>{int(sum(values))}</b><br>days",
                         x=0.5, y=0.5, font_size=14,
                         font_color="#e8eaf0", showarrow=False)])
    return fig


def main():
    with st.spinner("Fetching live Delhi AQI..."):
        fetch_and_update()

    raw_df, hist_df, live_log_df, today_aqi, today_cat = load_all_data()
    advice   = get_health_advice(today_aqi)
    aqi_col  = aqi_color(today_aqi)
    summary  = get_risk_summary(hist_df)
    monthly  = get_monthly_summary(hist_df)
    counts   = get_category_counts(hist_df)
    today_str= pd.Timestamp.now().strftime("%d %b %Y")
    pollutants = get_latest_pollutants()

    st.markdown('<div class="vayu-header">V &nbsp; A &nbsp; Y &nbsp; U</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="vayu-sub">AIR QUALITY INTELLIGENCE &nbsp;·&nbsp; DELHI &nbsp;·&nbsp; {today_str}</div>',
                unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Navigation")
        page = st.radio("Go to", ["Live Dashboard", "Pollutant Breakdown",
                             "Historical Context", "Forecast", "Personal Diary"])
        st.markdown("---")
        st.markdown(f"**Live AQI:** `{int(today_aqi)}`")
        st.markdown(f"**Category:** `{today_cat}`")
        pm25_est = pollutants.get('pm25') or round(today_aqi * 0.556, 1)
        pm10_est = pollutants.get('pm10') or round(today_aqi * 0.8, 1)
        no2_est  = pollutants.get('no2')  or round(today_aqi * 0.3, 1)
        o3_est   = pollutants.get('o3')   or round(today_aqi * 0.25, 1)
        src = "live" if pollutants else "est"
        st.markdown(f"**PM2.5:** `{pm25_est}` ({src})")
        st.markdown(f"**PM10:** `{pm10_est}` ({src})")
        st.markdown(f"**NO2:** `{no2_est}` ({src})")
        st.markdown(f"**O3:** `{o3_est}` ({src})")
        st.markdown("---")
        st.markdown("### PM2.5 Exposure")
        outdoor_mins = st.slider("Outdoor time today (mins)", 0, 480, 60, 10)
        pm25_val     = today_aqi * 0.556
        indoor_m     = 1440 - outdoor_mins
        effective    = (pm25_val * outdoor_mins + pm25_val * 0.5 * indoor_m) / 1440
        ratio        = effective / 15.0
        if ratio <= 1.0:   risk_lbl, risk_col = "Safe", "#22c55e"
        elif ratio <= 2.5: risk_lbl, risk_col = "Moderate", "#eab308"
        elif ratio <= 5.0: risk_lbl, risk_col = "Elevated", "#f97316"
        else:              risk_lbl, risk_col = "Severe", "#9333ea"
        st.metric("Effective PM2.5", f"{effective:.1f} µg/m³")
        st.metric("Excess ratio", f"{ratio:.2f}x")
        st.markdown(f'<span style="color:{risk_col};font-weight:bold;font-size:1.1rem">{risk_lbl}</span>',
                    unsafe_allow_html=True)
        st.markdown("---")
        st.markdown('<div class="signature">Designed by Sajal</div>',
                    unsafe_allow_html=True)

    
    if page == "Live Dashboard":

        # Alert banner for severe conditions
        if today_aqi > 300:
            st.error(f"SEVERE AIR QUALITY ALERT — AQI {int(today_aqi)} — "
                     f"{'DO NOT GO OUTSIDE' if today_aqi > 400 else 'MINIMIZE OUTDOOR EXPOSURE'}")

        col1, col2, col3 = st.columns([1, 1.8, 1])

        with col1:
            st.markdown('<div class="section-title">TODAY\'S AQI</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(make_speedometer(today_aqi, today_cat),
                            use_container_width=True,
                            config={"displayModeBar": False})
            st.markdown('<div class="section-title">AQI CONTEXT</div>',
                        unsafe_allow_html=True)
            thresholds = [(50,"Good","#22c55e"),(100,"Satisfactory","#84cc16"),
                          (200,"Moderate","#eab308"),(300,"Poor","#f97316"),
                          (400,"Very Poor","#ef4444")]
            for tval, tlbl, tcol in thresholds:
                st.markdown(f"""
                <div style="display:flex;align-items:center;margin-bottom:5px;gap:8px">
                    <span style="color:{tcol};font-size:0.75rem;font-weight:bold;width:90px">{tlbl}</span>
                    <div style="flex:1;background:#1e2230;border-radius:4px;height:8px">
                        <div style="width:{min(today_aqi/500*100,100):.0f}%;
                             background:{aqi_col};height:8px;border-radius:4px"></div>
                    </div>
                    <span style="color:#6b7280;font-size:0.72rem;width:28px">{tval}</span>
                </div>""", unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="section-title">HEALTH ADVISORY</div>',
                        unsafe_allow_html=True)
            for lbl, key in [("Outdoor Activity","outdoor"),("Mask","mask"),
                              ("Windows","windows"),("Children","children")]:
                st.markdown(f"""
                <div class="advisory-card" style="border-left-color:{advice['color']}">
                    <div class="advisory-label" style="color:{advice['color']}">{lbl}</div>
                    <p class="advisory-text">{advice[key]}</p>
                </div>""", unsafe_allow_html=True)

        with col3:
            st.markdown('<div class="section-title">HOW DOES TODAY COMPARE?</div>',
                        unsafe_allow_html=True)
            hist_avg = hist_df["aqi"].mean()
            pct_diff = ((today_aqi - hist_avg) / hist_avg) * 100
            vcol = "#ef4444" if pct_diff > 10 else ("#22c55e" if pct_diff < -10 else "#eab308")
            vtxt = (f"{abs(pct_diff):.0f}% worse than avg" if pct_diff > 10
                    else f"{abs(pct_diff):.0f}% better than avg" if pct_diff < -10
                    else "roughly average")
            for lbl, val, col, bold in [
                ("TODAY",           f"{int(today_aqi)}", aqi_col, True),
                ("Jan-Mar 25 Avg",  f"{hist_avg:.1f}",  "#9ba3b5", False),
                ("Jan-Mar 25 Worst",f"{hist_df['aqi'].max():.0f}","#ef4444", False),
                ("Jan-Mar 25 Best", f"{hist_df['aqi'].min():.0f}","#22c55e", False),
            ]:
                bg = f"background:{col}22;" if bold else ""
                fw = "font-weight:bold;" if bold else ""
                fs = "font-size:1.25rem;" if bold else "font-size:1rem;"
                st.markdown(f"""
                <div style="{bg}border:1px solid {col}{'88' if bold else '33'};
                     border-radius:8px;padding:10px 14px;margin-bottom:6px;
                     display:flex;justify-content:space-between;align-items:center">
                    <span style="color:#9ba3b5;font-size:0.8rem;{fw}">{lbl}</span>
                    <span style="color:{col};{fs}{fw}">{val}</span>
                </div>""", unsafe_allow_html=True)
            st.markdown(f"""
            <div style="background:{vcol}22;border:1.5px solid {vcol};
                 border-radius:8px;padding:10px;text-align:center;margin-top:4px">
                <span style="color:{vcol};font-weight:bold;font-size:0.85rem">{vtxt}</span>
            </div>""", unsafe_allow_html=True)

            st.markdown('<div class="section-title" style="margin-top:16px">QUICK TIPS</div>',
                        unsafe_allow_html=True)
            tips = (["Run air purifier indoors.", "Avoid gas stove cooking.", "Wet mop indoors."]
                    if today_aqi > 200
                    else ["Exercise before 8am.", "Indoor plants help.", "No candles today."]
                    if today_aqi > 100
                    else ["Great day outdoors.", "Open windows.", "Air out bedding."])
            for i, tip in enumerate(tips):
                st.markdown(f'<div class="tip-card">{i+1}. {tip}</div>',
                            unsafe_allow_html=True)

        st.markdown("---")
        col4, col5 = st.columns(2)
        with col4:
            st.markdown('<div class="section-title">SAFE HOURS FINDER</div>',
                        unsafe_allow_html=True)
            fig_sh, sh = make_safe_hours(today_aqi)
            st.plotly_chart(fig_sh, use_container_width=True,
                            config={"displayModeBar": False})
            if sh["safe_windows"]:
                wins = ", ".join([f"{s}:00-{e}:00" for s, e in sh["safe_windows"]])
                st.success(f"Safe windows: {wins}")
            else:
                st.error("No safe outdoor windows today.")

        with col5:
            st.markdown('<div class="section-title">DAILY AQI LOG</div>',
                        unsafe_allow_html=True)
            fig_log = make_daily_log(live_log_df)
            if fig_log:
                st.plotly_chart(fig_log, use_container_width=True,
                                config={"displayModeBar": False})
                if len(live_log_df) >= 7:
                    st.info(f"7-day average: {live_log_df['aqi'].values[-7:].mean():.0f} AQI")
                elif len(live_log_df) == 1:
                    st.caption("1 day collected — grows daily.")
            else:
                st.info("No live data yet. Fetcher populates this daily.")

  
    elif page == "Pollutant Breakdown":

        st.markdown('<div class="section-title">TODAY\'S POLLUTANT BREAKDOWN</div>',
                    unsafe_allow_html=True)

        if not pollutants:
            st.warning("No pollutant data available yet. Run the fetcher once and reload.")
        else:
            # Radar chart
            col1, col2 = st.columns([1.5, 1])
            with col1:
                fig_radar = make_pollutant_radar(pollutants)
                if fig_radar:
                    st.plotly_chart(fig_radar, use_container_width=True,
                                    config={"displayModeBar": False})

            with col2:
                st.markdown('<div class="section-title">POLLUTANT VALUES</div>',
                            unsafe_allow_html=True)
                pol_info = {
                    "pm25": ("PM2.5", "µg/m³", "Fine particles — most dangerous. Penetrate deep into lungs."),
                    "pm10": ("PM10",  "µg/m³", "Coarse particles — dust, pollen, mold spores."),
                    "no2":  ("NO2",   "µg/m³", "Nitrogen dioxide — from vehicles and industry."),
                    "o3":   ("O3",    "µg/m³", "Ozone — sunlight reacting with pollutants."),
                    "co":   ("CO",    "mg/m³", "Carbon monoxide — from incomplete combustion."),
                    "so2":  ("SO2",   "µg/m³", "Sulfur dioxide — from coal and power plants."),
                }
                refs = {"pm25":60,"pm10":100,"no2":80,"o3":100,"co":10,"so2":80}
                for key, (name, unit, desc) in pol_info.items():
                    val = pollutants.get(key)
                    if val is None:
                        continue
                    pct  = min((val / refs[key]) * 100, 150)
                    pcol = "#22c55e" if pct < 50 else ("#eab308" if pct < 100 else "#ef4444")
                    st.markdown(f"""
                    <div class="pollutant-card">
                        <div style="display:flex;justify-content:space-between;align-items:center">
                            <span style="color:#e8eaf0;font-weight:bold;font-size:1rem">{name}</span>
                            <span style="color:{pcol};font-weight:bold;font-size:1.1rem">{val} {unit}</span>
                        </div>
                        <div style="background:#1e2230;border-radius:4px;height:6px;margin:8px 0">
                            <div style="width:{min(pct,100):.0f}%;background:{pcol};height:6px;border-radius:4px"></div>
                        </div>
                        <span style="color:#6b7280;font-size:0.75rem">{desc}</span>
                    </div>""", unsafe_allow_html=True)

            st.markdown("---")
            st.markdown('<div class="section-title">WHAT THIS MEANS</div>',
                        unsafe_allow_html=True)
            dominant = max(
                {k: pollutants[k] for k in ["pm25","pm10","no2","o3"]
                 if pollutants.get(k) is not None},
                key=lambda k: pollutants[k], default="pm25")
            explanations = {
                "pm25": "PM2.5 is the dominant pollutant today. These fine particles are the most dangerous — they bypass your nose and throat and lodge deep in lung tissue. Wear an N95 mask which filters PM2.5. A surgical mask does NOT protect against PM2.5.",
                "pm10": "PM10 is the dominant pollutant today. These are coarser particles from dust, construction, and wind. A standard surgical mask provides some protection. Keep windows closed to prevent indoor buildup.",
                "no2":  "NO2 is elevated today, likely from heavy traffic. It irritates airways and worsens asthma. Avoid roads and highways. Indoor air purifiers with activated carbon help with NO2.",
                "o3":   "Ozone is elevated today. O3 forms when sunlight hits vehicle exhaust — worst in the afternoon. Avoid outdoor exercise between 12pm and 6pm. Morning air will be cleaner.",
            }
            st.info(explanations.get(dominant, "Multiple pollutants are elevated. Follow general AQI precautions."))

   
    elif page == "Historical Context":

        st.markdown('<div class="section-title">AQI TIMELINE — DELHI JAN-MAR 2025</div>',
                    unsafe_allow_html=True)
        st.plotly_chart(make_timeline(hist_df), use_container_width=True,
                        config={"displayModeBar": False})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg AQI", summary["avg_aqi"], summary["overall_cat"])
        c2.metric("Worst Day", f"{summary['worst_day']} ({summary['worst_aqi']})")
        c3.metric("Best Day", f"{summary['best_day']} ({summary['best_aqi']})")
        c4.metric("Spike Events", summary["spike_events"])

        st.markdown("---")
        c5, c6 = st.columns(2)
        with c5:
            st.markdown('<div class="section-title">MONTHLY AVERAGE AQI</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(make_monthly_bar(monthly), use_container_width=True,
                            config={"displayModeBar": False})
        with c6:
            st.markdown('<div class="section-title">CATEGORY BREAKDOWN</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(make_donut(counts), use_container_width=True,
                            config={"displayModeBar": False})

    elif page == "Forecast":

        st.markdown('<div class="section-title">7-DAY AQI FORECAST</div>',
                    unsafe_allow_html=True)
        fig_fc = make_forecast_chart(hist_df)
        if fig_fc:
            st.plotly_chart(fig_fc, use_container_width=True,
                            config={"displayModeBar": False})
        fc_df = get_forecast(hist_df, days=7)
        if not fc_df.empty:
            st.markdown('<div class="section-title">FORECAST TABLE</div>',
                        unsafe_allow_html=True)
            fc_display = fc_df.copy()
            fc_display["date"] = fc_display["date"].dt.strftime("%d %b %Y")
            fc_display.columns = ["Date","Forecast AQI","Lower Band","Upper Band","Category"]
            st.dataframe(fc_display, use_container_width=True, hide_index=True)
        bt = get_backtest(hist_df)
        if bt["mae"] is not None:
            st.markdown("---")
            st.markdown('<div class="section-title">BACKTEST ACCURACY</div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.metric("MAE", f"{bt['mae']} AQI units")
            c2.metric("RMSE", f"{bt['rmse']} AQI units")

    elif page == "Personal Diary":

        col1, col2 = st.columns([1, 1.5])

        with col1:
            st.markdown('<div class="section-title">LOG HOW YOU FEEL TODAY</div>',
                        unsafe_allow_html=True)
            st.markdown(f"**Today's AQI: {int(today_aqi)} [{today_cat}]**")
            symptoms = st.multiselect(
                "Select symptoms",
                ["Fine","Headache","Itchy eyes","Cough",
                 "Throat irritation","Breathing difficulty","Fatigue","Runny nose"])
            custom = st.text_input("Custom note", placeholder="How are you feeling?")

            if st.button("Save to Diary", type="primary", use_container_width=True):
                note = ", ".join(symptoms) if symptoms else ""
                if custom.strip():
                    note = (note + " | " + custom.strip()) if note else custom.strip()
                if not note: note = "No symptoms noted"
                entry = {"date": pd.Timestamp.now().strftime("%Y-%m-%d"),
                         "time": pd.Timestamp.now().strftime("%H:%M"),
                         "aqi": int(today_aqi), "category": today_cat, "note": note}
                entries = load_diary()
                entries.append(entry)
                save_diary(entries)
                st.success(f"Saved! AQI {int(today_aqi)} — {note}")
                st.rerun()

        with col2:
            st.markdown('<div class="section-title">DIARY LOG</div>',
                        unsafe_allow_html=True)
            entries = load_diary()
            if not entries:
                st.info("No entries yet. Save your first entry!")
            else:
                for e in reversed(entries[-20:]):
                    col = aqi_color(e["aqi"])
                    st.markdown(f"""
                    <div class="diary-entry" style="border-left-color:{col}">
                        <span style="color:#6b7280;font-size:0.75rem">{e['date']} {e.get('time','')}</span><br>
                        <span style="color:{col};font-weight:bold">AQI {e['aqi']} [{e['category']}]</span>
                        <span style="color:#e8eaf0;font-size:0.88rem"> — {e['note']}</span>
                    </div>""", unsafe_allow_html=True)

                if len(entries) >= 3:
                    st.markdown('<div class="section-title" style="margin-top:16px">AQI WHEN YOU LOGGED</div>',
                                unsafe_allow_html=True)
                    diary_df = pd.DataFrame(entries)
                    diary_df["date"] = pd.to_datetime(diary_df["date"])
                    fig_d = px.line(diary_df, x="date", y="aqi", markers=True,
                                   color_discrete_sequence=["#38bdf8"],
                                   hover_data=["note","category"])
                    fig_d.update_layout(
                        height=200, paper_bgcolor="#0d0f14",
                        plot_bgcolor="#13161e",
                        margin=dict(t=10,b=10,l=40,r=10),
                        xaxis=dict(gridcolor="#1e2230",color="#6b7280"),
                        yaxis=dict(gridcolor="#1e2230",color="#6b7280",title="AQI"),
                        showlegend=False)
                    st.plotly_chart(fig_d, use_container_width=True,
                                    config={"displayModeBar": False})


main()