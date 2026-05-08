"""
dashboard.py  -  VAYU  |  Air Quality Intelligence  |  Delhi
Designed by Sajal
"""

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.image as mpimg
from matplotlib.widgets import Slider, Button, TextBox
from matplotlib.patches import Arc
import warnings
warnings.filterwarnings("ignore")

from core.database import init_db, load_df as _load_raw
from core.analytics import (
    load_enriched, get_monthly_summary, get_category_counts,
    get_risk_summary, get_safe_hours, HIGH_RISK_AQI
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BG_IMG   = os.path.join(BASE_DIR, "assets", "bg.png")
DIARY_PATH = os.path.join(BASE_DIR, "data", "diary.json")

BG      = "#0d0f14"
PANEL   = "#13161ecc"
BORDER  = "#1e2230"
TEXT    = "#e8eaf0"
SUBTEXT = "#9ba3b5"
ACCENT  = "#f97316"
ACCENT2 = "#38bdf8"
GOOD    = "#22c55e"
SAT     = "#84cc16"
MOD     = "#eab308"
POOR    = "#f97316"
VPOOR   = "#ef4444"
SEVERE  = "#9333ea"

CAT_COLORS = {
    "Good": GOOD, "Satisfactory": SAT, "Moderate": MOD,
    "Poor": POOR, "Very Poor": VPOOR, "Severe": SEVERE
}
MONTHS_SHORT = ["Jan","Feb","Mar","Apr","May","Jun",
                "Jul","Aug","Sep","Oct","Nov","Dec"]

def aqi_color(aqi):
    if aqi <= 50:  return GOOD
    if aqi <= 100: return SAT
    if aqi <= 200: return MOD
    if aqi <= 300: return POOR
    if aqi <= 400: return VPOOR
    return SEVERE

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor("#13161eee")
    ax.tick_params(colors=SUBTEXT, labelsize=8)
    ax.xaxis.label.set_color(SUBTEXT)
    ax.yaxis.label.set_color(SUBTEXT)
    for sp in ax.spines.values(): sp.set_edgecolor(BORDER)
    if title: ax.set_title(title, color=TEXT, fontsize=9,
                           fontweight="bold", pad=6, loc="left")
    if xlabel: ax.set_xlabel(xlabel, fontsize=8)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(axis="y", color=BORDER, linewidth=0.5, linestyle="--", alpha=0.5)
    ax.grid(axis="x", color=BORDER, linewidth=0.3, linestyle=":", alpha=0.3)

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
        return {"outdoor":"Safe for all activities.",
                "mask":"No mask needed.",
                "windows":"Open windows freely.",
                "children":"Safe all day outdoors.", "color": GOOD}
    elif aqi <= 100:
        return {"outdoor":"Fine for most. Sensitive groups limit runs.",
                "mask":"No mask needed.",
                "windows":"Windows can stay open.",
                "children":"Safe to play outside.", "color": SAT}
    elif aqi <= 200:
        return {"outdoor":"Avoid intense exercise. Short walks ok.",
                "mask":"Mask if outside over 30 min.",
                "windows":"Close windows 11am to 6pm.",
                "children":"Morning play only, before 9am.", "color": MOD}
    elif aqi <= 300:
        return {"outdoor":"Only essential trips outside.",
                "mask":"N95 strongly recommended.",
                "windows":"Keep all windows closed.",
                "children":"No outdoor play.", "color": POOR}
    elif aqi <= 400:
        return {"outdoor":"Stay indoors. WFH if possible.",
                "mask":"N95 mandatory outdoors.",
                "windows":"Seal windows. Purifier on high.",
                "children":"No outdoor activity.", "color": VPOOR}
    else:
        return {"outdoor":"Do NOT go outside.",
                "mask":"N95 plus goggles for emergency exit.",
                "windows":"Seal all openings.",
                "children":"School should be closed.", "color": SEVERE}

def get_seasonal_context(today_aqi, hist_df):
    hist_avg = hist_df["aqi"].mean()
    hist_max = hist_df["aqi"].max()
    hist_min = hist_df["aqi"].min()
    pct = ((today_aqi - hist_avg) / hist_avg) * 100
    if pct > 10:
        verdict = f"{abs(pct):.0f}% worse than Jan-Mar 2025 avg"
        col = VPOOR
    elif pct < -10:
        verdict = f"{abs(pct):.0f}% better than Jan-Mar 2025 avg"
        col = GOOD
    else:
        verdict = "roughly average vs Jan-Mar 2025"
        col = MOD
    return {"hist_avg": round(hist_avg,1), "hist_max": round(hist_max,1),
            "hist_min": round(hist_min,1), "verdict": verdict, "color": col}



def draw_speedometer(ax, aqi, category):
    ax.set_facecolor("#0d0f14dd")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-0.65, 1.35)
    ax.set_aspect("equal")

    zones = [
        (0,   50,  GOOD,   "Good"),
        (50,  100, SAT,    "Sat"),
        (100, 200, MOD,    "Mod"),
        (200, 300, POOR,   "Poor"),
        (300, 400, VPOOR,  "V.Poor"),
        (400, 500, SEVERE, "Severe"),
    ]
    max_aqi = 500

    for lo, hi, col, lbl in zones:
        ang_lo = 180 - (lo / max_aqi) * 180
        ang_hi = 180 - (hi / max_aqi) * 180
        for r, lw in [(1.05, 16), (0.80, 16)]:
            arc = Arc((0, 0), 2*r, 2*r,
                      angle=0, theta1=ang_hi, theta2=ang_lo,
                      color=col, linewidth=lw)
            ax.add_patch(arc)
        gap = Arc((0, 0), 2*1.05, 2*1.05,
                  angle=0, theta1=ang_hi-0.4, theta2=ang_hi+0.4,
                  color=BG, linewidth=18)
        ax.add_patch(gap)
        gap2 = Arc((0, 0), 2*0.80, 2*0.80,
                   angle=0, theta1=ang_hi-0.4, theta2=ang_hi+0.4,
                   color=BG, linewidth=18)
        ax.add_patch(gap2)

    inner = Arc((0, 0), 2*0.78, 2*0.78,
                angle=0, theta1=0, theta2=180,
                color="#0d0f14", linewidth=12)
    ax.add_patch(inner)

    needle_aqi = min(aqi, max_aqi)
    needle_ang = np.radians(180 - (needle_aqi / max_aqi) * 180)
    nx = 0.90 * np.cos(needle_ang)
    ny = 0.90 * np.sin(needle_ang)
    ax.annotate("", xy=(nx, ny), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->, head_width=0.07, head_length=0.06",
                                color=TEXT, lw=2.5))
    circle = plt.Circle((0, 0), 0.07, color=TEXT, zorder=5)
    ax.add_patch(circle)

    for lo, hi, col, lbl in zones:
        mid_aqi = (lo + hi) / 2
        mid_ang = np.radians(180 - (mid_aqi / max_aqi) * 180)
        lx = 1.20 * np.cos(mid_ang)
        ly = 1.20 * np.sin(mid_ang)
        ax.text(lx, ly, lbl, ha="center", va="center",
                color=col, fontsize=5.5, fontweight="bold")

    for tick_val in [0, 100, 200, 300, 400, 500]:
        tang = np.radians(180 - (tick_val / max_aqi) * 180)
        ax.plot([0.73*np.cos(tang), 0.78*np.cos(tang)],
                [0.73*np.sin(tang), 0.78*np.sin(tang)],
                color=SUBTEXT, linewidth=1.0)
        ax.text(0.64*np.cos(tang), 0.64*np.sin(tang),
                str(tick_val), ha="center", va="center",
                color=SUBTEXT, fontsize=4.8)

    aqi_col = aqi_color(aqi)
    ax.text(0, 0.12, str(int(aqi)),
            ha="center", va="center",
            color=aqi_col, fontsize=28, fontweight="bold")
    ax.text(0, -0.18, category.upper(),
            ha="center", va="center",
            color=aqi_col, fontsize=9, fontweight="bold")
    ax.text(0, -0.40, "TODAY'S AQI",
            ha="center", va="center",
            color=SUBTEXT, fontsize=6.5, fontweight="bold")
    ax.text(0, -0.52, "Source: WAQI / Delhi",
            ha="center", va="center",
            color=SUBTEXT, fontsize=5.5)



def launch_main_dashboard(today_aqi, today_cat, today_date_str,
                          hist_df, live_log_df):

    advice  = get_health_advice(today_aqi)
    context = get_seasonal_context(today_aqi, hist_df)
    sh      = get_safe_hours(today_aqi, safe_threshold=100.0)
    aqi_col = aqi_color(today_aqi)

    fig = plt.figure(figsize=(24, 13), facecolor=BG)
    fig.canvas.manager.set_window_title("VAYU  |  Air Quality Intelligence  |  Delhi")

    if os.path.exists(BG_IMG):
        try:
            img = mpimg.imread(BG_IMG)
            ax_bg = fig.add_axes([0, 0, 1, 1], zorder=-1)
            ax_bg.imshow(img, aspect="auto", extent=[0,1,0,1],
                         alpha=0.13, zorder=-1)
            ax_bg.set_axis_off()
        except: pass

    fig.text(0.5, 0.978,
             "V  A  Y  U",
             ha="center", va="top", color=ACCENT2,
             fontsize=20, fontweight="bold", fontfamily="monospace",
             alpha=0.95)
    fig.text(0.5, 0.952,
             f"AIR QUALITY INTELLIGENCE  .  DELHI  .  {today_date_str}",
             ha="center", va="top", color=TEXT,
             fontsize=9.5, fontfamily="monospace", alpha=0.85)

    gs = gridspec.GridSpec(3, 5, figure=fig,
                           hspace=0.62, wspace=0.40,
                           left=0.03, right=0.98,
                           top=0.930, bottom=0.095)

    ax_speed    = fig.add_subplot(gs[0, 0])
    ax_advice   = fig.add_subplot(gs[0, 1:3])
    ax_hist     = fig.add_subplot(gs[0, 3])
    ax_diary    = fig.add_subplot(gs[0, 4])
    ax_sh       = fig.add_subplot(gs[1, 0:2])
    ax_log      = fig.add_subplot(gs[1, 2:4])
    ax_diarylog = fig.add_subplot(gs[1, 4])
    ax_exp      = fig.add_subplot(gs[2, 0:2])
    ax_tips     = fig.add_subplot(gs[2, 2:4])
    ax_ctx      = fig.add_subplot(gs[2, 4])

    ax_exp_sl    = fig.add_axes([0.03, 0.040, 0.37, 0.019], facecolor=BG)
    ax_btn_hist  = fig.add_axes([0.795, 0.026, 0.185, 0.034], facecolor=PANEL)
    ax_diary_tb  = fig.add_axes([0.772, 0.848, 0.200, 0.026], facecolor=PANEL)
    ax_diary_btn = fig.add_axes([0.772, 0.812, 0.200, 0.026], facecolor=PANEL)

    # ── SPEEDOMETER ───────────────────────────────────────────────────────────
    draw_speedometer(ax_speed, today_aqi, today_cat)

    # ── HEALTH ADVISORY ───────────────────────────────────────────────────────
    ax_advice.set_facecolor("#0d0f14cc")
    for sp in ax_advice.spines.values(): sp.set_edgecolor(BORDER)
    ax_advice.set_xticks([]); ax_advice.set_yticks([])
    ax_advice.text(0.02, 0.97,
                   "HEALTH ADVISORY  --  What this means for you today",
                   transform=ax_advice.transAxes, color=TEXT,
                   fontsize=9, fontweight="bold", va="top")

    advice_cards = [
        ("Outdoor Activity", advice["outdoor"]),
        ("Mask",             advice["mask"]),
        ("Windows",          advice["windows"]),
        ("Children",         advice["children"]),
    ]
    positions = [(0.01, 0.52), (0.505, 0.52),
                 (0.01, 0.06), (0.505, 0.06)]
    cw, ch = 0.485, 0.42

    for (x, y), (lbl, txt) in zip(positions, advice_cards):
        ax_advice.add_patch(mpatches.FancyBboxPatch(
            (x, y), cw, ch,
            transform=ax_advice.transAxes, boxstyle="round,pad=0.02",
            facecolor="#13161ecc", edgecolor=advice["color"] + "88",
            linewidth=1.2, clip_on=False))
        ax_advice.text(x + 0.025, y + ch - 0.06, lbl,
                       transform=ax_advice.transAxes,
                       color=advice["color"], fontsize=8,
                       fontweight="bold", va="top")
        words = txt.split()
        lines, line = [], ""
        for w in words:
            if len(line) + len(w) + 1 > 34:
                lines.append(line); line = w
            else:
                line = (line + " " + w).strip()
        if line: lines.append(line)
        for li, l in enumerate(lines[:3]):
            ax_advice.text(x + 0.025, y + ch - 0.24 - li*0.13, l,
                           transform=ax_advice.transAxes,
                           color=TEXT, fontsize=7.5, va="top")

    # ── HISTORICAL COMPARISON ─────────────────────────────────────────────────
    ax_hist.set_facecolor("#0d0f14cc")
    for sp in ax_hist.spines.values(): sp.set_edgecolor(BORDER)
    ax_hist.set_xticks([]); ax_hist.set_yticks([])
    ax_hist.text(0.5, 0.97, "HOW DOES TODAY COMPARE?",
                 ha="center", transform=ax_hist.transAxes,
                 color=TEXT, fontsize=8.5, fontweight="bold", va="top")

    compare_rows = [
        ("TODAY",            f"{int(today_aqi)}", aqi_col, True),
        ("Jan-Mar 25 Avg",   f"{context['hist_avg']}", SUBTEXT, False),
        ("Jan-Mar 25 Worst", f"{context['hist_max']}", VPOOR, False),
        ("Jan-Mar 25 Best",  f"{context['hist_min']}", GOOD, False),
    ]
    for i, (lbl, val, col, bold) in enumerate(compare_rows):
        y = 0.80 - i * 0.172
        ax_hist.add_patch(mpatches.FancyBboxPatch(
            (0.03, y - 0.075), 0.94, 0.148,
            transform=ax_hist.transAxes, boxstyle="round,pad=0.01",
            facecolor=col+"22" if bold else "#13161ecc",
            edgecolor=col if bold else col+"44",
            linewidth=1.5 if bold else 0.8, clip_on=False))
        ax_hist.text(0.08, y, lbl,
                     transform=ax_hist.transAxes,
                     color=TEXT if bold else SUBTEXT,
                     fontsize=7.5 if bold else 7, va="center",
                     fontweight="bold" if bold else "normal")
        ax_hist.text(0.92, y, val,
                     transform=ax_hist.transAxes,
                     color=col, fontsize=11 if bold else 9,
                     fontweight="bold", va="center", ha="right")

    ax_hist.add_patch(mpatches.FancyBboxPatch(
        (0.03, 0.025), 0.94, 0.115,
        transform=ax_hist.transAxes, boxstyle="round,pad=0.02",
        facecolor=context["color"]+"22", edgecolor=context["color"],
        linewidth=1.5, clip_on=False))
    ax_hist.text(0.5, 0.082, context["verdict"],
                 transform=ax_hist.transAxes, ha="center",
                 color=context["color"], fontsize=7, fontweight="bold")

    # ── PERSONAL DIARY INPUT ──────────────────────────────────────────────────
    ax_diary.set_facecolor("#0d0f14cc")
    for sp in ax_diary.spines.values(): sp.set_edgecolor(BORDER)
    ax_diary.set_xticks([]); ax_diary.set_yticks([])
    ax_diary.text(0.5, 0.97, "PERSONAL AQI DIARY",
                  ha="center", transform=ax_diary.transAxes,
                  color=ACCENT2, fontsize=9, fontweight="bold", va="top")
    ax_diary.text(0.5, 0.86, "How are you feeling today?",
                  ha="center", transform=ax_diary.transAxes,
                  color=TEXT, fontsize=7.8, va="top")
    ax_diary.text(0.5, 0.77, "Type note below and save",
                  ha="center", transform=ax_diary.transAxes,
                  color=SUBTEXT, fontsize=7, va="top")

    symptoms_list = ["Fine", "Headache", "Itchy eyes",
                     "Cough", "Throat irritation", "Breathing difficulty"]
    for si, sym in enumerate(symptoms_list):
        r, c = divmod(si, 2)
        x = 0.04 + c * 0.50
        y = 0.65 - r * 0.13
        ax_diary.add_patch(mpatches.FancyBboxPatch(
            (x, y - 0.065), 0.44, 0.10,
            transform=ax_diary.transAxes, boxstyle="round,pad=0.01",
            facecolor=PANEL, edgecolor=ACCENT2+"44", linewidth=0.8,
            clip_on=False))
        ax_diary.text(x + 0.22, y - 0.015, sym,
                      transform=ax_diary.transAxes, ha="center",
                      color=SUBTEXT, fontsize=6.8)

    ax_diary.text(0.05, 0.24, "Or type custom note:",
                  transform=ax_diary.transAxes,
                  color=SUBTEXT, fontsize=7, va="top")

    diary_tb = TextBox(ax_diary_tb, "", initial="",
                       color="#13161e", hovercolor=BORDER, label_pad=0.02)
    diary_tb.label.set_color(SUBTEXT)
    diary_tb.text_disp.set_color(TEXT)
    diary_tb.text_disp.set_fontsize(8)

    diary_entries = load_diary()
    status_text   = [None]

    def refresh_diary_log():
        ax_diarylog.cla()
        ax_diarylog.set_facecolor("#0d0f14cc")
        for sp in ax_diarylog.spines.values(): sp.set_edgecolor(BORDER)
        ax_diarylog.set_xticks([]); ax_diarylog.set_yticks([])
        ax_diarylog.set_title("Diary Log", color=TEXT,
                              fontsize=8.5, fontweight="bold",
                              pad=6, loc="left")
        entries = load_diary()
        if not entries:
            ax_diarylog.text(0.5, 0.5, "No entries yet.\nSave your first entry!",
                             transform=ax_diarylog.transAxes,
                             ha="center", va="center",
                             color=SUBTEXT, fontsize=8)
        else:
            recent = entries[-6:][::-1]
            for i, e in enumerate(recent):
                y = 0.91 - i * 0.155
                col = aqi_color(e["aqi"])
                ax_diarylog.add_patch(mpatches.FancyBboxPatch(
                    (0.02, y - 0.105), 0.96, 0.128,
                    transform=ax_diarylog.transAxes,
                    boxstyle="round,pad=0.01",
                    facecolor="#13161ecc", edgecolor=col+"55",
                    linewidth=0.8, clip_on=False))
                ax_diarylog.text(0.05, y - 0.015,
                                 f"{e['date']}  {e.get('time','')}",
                                 transform=ax_diarylog.transAxes,
                                 color=SUBTEXT, fontsize=6, va="center")
                ax_diarylog.text(0.05, y - 0.072,
                                 f"AQI {e['aqi']} [{e['category']}]  --  {e['note'][:26]}",
                                 transform=ax_diarylog.transAxes,
                                 color=col, fontsize=6.5,
                                 fontweight="bold", va="center")
        fig.canvas.draw_idle()

    def save_diary_entry(event=None):
        note = diary_tb.text.strip()
        if not note: note = "No symptoms noted"
        entry = {
            "date"    : pd.Timestamp.now().strftime("%Y-%m-%d"),
            "time"    : pd.Timestamp.now().strftime("%H:%M"),
            "aqi"     : int(today_aqi),
            "category": today_cat,
            "note"    : note,
        }
        entries = load_diary()
        entries.append(entry)
        save_diary(entries)
        diary_tb.set_val("")
        if status_text[0]:
            status_text[0].set_text(f"Saved! AQI={entry['aqi']}")
        refresh_diary_log()

    btn_diary = Button(ax_diary_btn, "Save to Diary",
                       color=ACCENT+"44", hovercolor=ACCENT+"88")
    btn_diary.label.set_color(TEXT)
    btn_diary.label.set_fontsize(8)
    btn_diary.label.set_fontweight("bold")
    btn_diary.on_clicked(save_diary_entry)

    status_text[0] = ax_diary.text(
        0.5, 0.07, "", ha="center",
        transform=ax_diary.transAxes, color=GOOD, fontsize=7)

    refresh_diary_log()

    # ── SAFE HOURS ────────────────────────────────────────────────────────────
    style_ax(ax_sh, title="Safe Hours Finder  (based on today's AQI)",
             xlabel="Hour of Day", ylabel="Est. AQI")
    hours  = np.arange(24)
    hourly = sh["hourly_aqi"]
    ax_sh.bar(hours, hourly, color=[aqi_color(v) for v in hourly],
              width=0.8, edgecolor=BG, linewidth=0.5, alpha=0.9)
    ax_sh.axhline(sh["threshold"], color=GOOD, linewidth=1.2,
                  linestyle="--", alpha=0.9,
                  label=f"Safe limit (AQI {sh['threshold']})")
    for (s, e) in sh["safe_windows"]:
        ax_sh.axvspan(s - 0.5, e + 0.5, color=GOOD, alpha=0.10)
    best_h = sh["best_hour"]
    ax_sh.annotate(f"Best\n{best_h}:00",
                   xy=(best_h, hourly[best_h]),
                   xytext=(best_h + 1.5, hourly[best_h] + 18),
                   arrowprops=dict(arrowstyle="->", color=GOOD),
                   color=GOOD, fontsize=7.5, fontweight="bold")
    ax_sh.set_xticks(range(0, 24, 3))
    ax_sh.set_xticklabels([f"{h}:00" for h in range(0, 24, 3)],
                          rotation=25, fontsize=7, color=SUBTEXT)
    ax_sh.legend(facecolor=PANEL, edgecolor=BORDER,
                 labelcolor=TEXT, fontsize=7.5)
    ax_sh.set_ylim(0, max(hourly) * 1.28)
    if sh["safe_windows"]:
        win_str = ", ".join([f"{s}:00-{e}:00" for s, e in sh["safe_windows"]])
        ax_sh.text(0.5, 0.97, f"Safe windows: {win_str}",
                   transform=ax_sh.transAxes, ha="center", va="top",
                   color=GOOD, fontsize=7.5, fontweight="bold")
    else:
        ax_sh.text(0.5, 0.97, "No safe outdoor windows today",
                   transform=ax_sh.transAxes, ha="center", va="top",
                   color=VPOOR, fontsize=7.5, fontweight="bold")

    # ── DAILY LOG ─────────────────────────────────────────────────────────────
    style_ax(ax_log, title="Daily AQI Log  (live collected data)")
    ax_log.grid(visible=False)

    if not live_log_df.empty:
        log      = live_log_df.copy().sort_values("date").tail(30)
        log_dates= log["date"].values
        log_aqis = log["aqi"].values
        bars = ax_log.bar(range(len(log)), log_aqis,
                          color=[aqi_color(v) for v in log_aqis],
                          width=0.7, edgecolor=BG, linewidth=0.5, alpha=0.9)
        for i, val in enumerate(log_aqis):
            ax_log.text(i, val + 3, str(int(val)),
                        ha="center", fontsize=6.5,
                        color=TEXT, fontweight="bold")
        ax_log.set_xticks(range(len(log)))
        ax_log.set_xticklabels(
            [pd.Timestamp(d).strftime("%d %b") for d in log_dates],
            rotation=35, fontsize=6.5, color=SUBTEXT)
        ax_log.set_ylim(0, max(log_aqis) * 1.28)
        if len(log) > 2:
            z = np.polyfit(range(len(log)), log_aqis, 1)
            p = np.poly1d(z)
            tcol = VPOOR if z[0] > 0 else GOOD
            tlbl = "Worsening" if z[0] > 0 else "Improving"
            ax_log.plot(range(len(log)), p(range(len(log))),
                        color=tcol, linewidth=1.5,
                        linestyle="--", alpha=0.9, label=f"Trend: {tlbl}")
            ax_log.legend(facecolor=PANEL, edgecolor=BORDER,
                          labelcolor=TEXT, fontsize=7.5)
        if len(log) >= 7:
            avg7 = np.mean(log_aqis[-7:])
            txt  = f"7-day avg: {avg7:.0f}"
            if len(log_aqis) >= 14:
                diff = avg7 - np.mean(log_aqis[-14:-7])
                sign = "+" if diff > 0 else ""
                txt += f"  ({sign}{diff:.0f} vs prev week)"
            ax_log.text(0.02, 0.96, txt,
                        transform=ax_log.transAxes, ha="left", va="top",
                        color=ACCENT2, fontsize=8, fontweight="bold")
        elif len(log) == 1:
            ax_log.text(0.5, 0.88, "1 day collected -- chart grows daily",
                        transform=ax_log.transAxes, ha="center",
                        color=SUBTEXT, fontsize=7.5)
    else:
        ax_log.text(0.5, 0.5, "No live data yet.\nFetcher populates this daily.",
                    transform=ax_log.transAxes, ha="center", va="center",
                    color=SUBTEXT, fontsize=9)

    # ── EXPOSURE CALCULATOR ───────────────────────────────────────────────────
    AQI_TO_PM25 = 0.556
    WHO_LIMIT   = 15.0

    def draw_exposure(mins):
        ax_exp.cla()
        ax_exp.set_facecolor("#13161eee")
        for sp in ax_exp.spines.values(): sp.set_edgecolor(BORDER)
        ax_exp.set_xticks([]); ax_exp.set_yticks([])
        ax_exp.set_title("PM2.5 Exposure Calculator  (today's AQI)",
                         color=TEXT, fontsize=9, fontweight="bold",
                         pad=6, loc="left")
        pm25      = today_aqi * AQI_TO_PM25
        indoor_m  = 1440 - mins
        effective = (pm25 * mins + pm25 * 0.5 * indoor_m) / 1440
        ratio     = effective / WHO_LIMIT
        if ratio <= 1.0:   risk, rcol = "Within Safe Limits", GOOD
        elif ratio <= 2.5: risk, rcol = "Moderately Elevated", MOD
        elif ratio <= 5.0: risk, rcol = "Significantly Elevated", POOR
        else:              risk, rcol = "Severely Elevated", SEVERE

        rows = [
            ("Outdoor time today",  f"{int(mins)} min"),
            ("Today AQI",           str(int(today_aqi))),
            ("Est. PM2.5 outdoors", f"{pm25:.1f} ug/m3"),
            ("Effective 24h dose",  f"{effective:.1f} ug/m3"),
            ("WHO safe limit",      f"{WHO_LIMIT} ug/m3"),
            ("Excess ratio",        f"{ratio:.2f}x"),
        ]
        row_h = 0.118
        for i, (lbl, val) in enumerate(rows):
            y = 0.88 - i * row_h
            ax_exp.text(0.04, y, lbl, transform=ax_exp.transAxes,
                        color=SUBTEXT, fontsize=8, va="center")
            ax_exp.text(0.96, y, val, transform=ax_exp.transAxes,
                        color=TEXT, fontsize=9, va="center",
                        ha="right", fontweight="bold")
            ax_exp.plot([0.03, 0.97],
                        [y - row_h*0.42, y - row_h*0.42],
                        color=BORDER, linewidth=0.4,
                        transform=ax_exp.transAxes, clip_on=False)

        ax_exp.add_patch(mpatches.FancyBboxPatch(
            (0.04, 0.04), 0.92, 0.10,
            transform=ax_exp.transAxes, boxstyle="round,pad=0.02",
            facecolor=rcol+"33", edgecolor=rcol,
            linewidth=1.5, clip_on=False))
        ax_exp.text(0.5, 0.09, risk, transform=ax_exp.transAxes,
                    ha="center", color=rcol, fontsize=10, fontweight="bold")

    exp_slider = Slider(ax_exp_sl, "Outdoor time (mins)",
                        valmin=0, valmax=480, valinit=60,
                        valstep=10, color=ACCENT)
    exp_slider.label.set_color(TEXT)
    exp_slider.label.set_fontsize(7.5)
    exp_slider.valtext.set_color(ACCENT)
    draw_exposure(60)
    exp_slider.on_changed(
        lambda v: (draw_exposure(v), fig.canvas.draw_idle()))

    # ── TIPS ──────────────────────────────────────────────────────────────────
    ax_tips.set_facecolor("#13161eee")
    for sp in ax_tips.spines.values(): sp.set_edgecolor(BORDER)
    ax_tips.set_xticks([]); ax_tips.set_yticks([])
    ax_tips.set_title("QUICK TIPS FOR TODAY", color=TEXT,
                      fontsize=9, fontweight="bold", pad=6, loc="left")

    if today_aqi > 200:
        tips = ["Run air purifier on medium-high indoors.",
                "Avoid cooking on gas stove -- adds indoor pollution.",
                "Use wet mopping instead of dry dusting.",
                f"Best outdoor time: {best_h}:00 (lowest AQI estimate).",
                "Stay hydrated -- helps cope with particulate exposure."]
    elif today_aqi > 100:
        tips = ["Exercise indoors or before 8am.",
                "Indoor plants (spider plant, peace lily) help air quality.",
                "Avoid burning incense or candles today.",
                f"Best outdoor time: {best_h}:00 (lowest AQI estimate).",
                "Stay hydrated."]
    else:
        tips = ["Great day for outdoor exercise and fresh air.",
                "Open windows for natural ventilation.",
                "Good day to air out mattresses and carpets.",
                f"Best outdoor time: {best_h}:00 (lowest AQI estimate).",
                "Stay hydrated."]

    for i, tip in enumerate(tips[:5]):
        y = 0.85 - i * 0.175
        ax_tips.add_patch(mpatches.FancyBboxPatch(
            (0.02, y - 0.075), 0.96, 0.145,
            transform=ax_tips.transAxes, boxstyle="round,pad=0.02",
            facecolor="#13161ecc", edgecolor=BORDER,
            linewidth=0.8, clip_on=False))
        ax_tips.text(0.05, y, f"{i+1}.  {tip}",
                     transform=ax_tips.transAxes,
                     color=TEXT, fontsize=7.8, va="center")

    # ── AQI CONTEXT ───────────────────────────────────────────────────────────
    ax_ctx.set_facecolor("#0d0f14cc")
    for sp in ax_ctx.spines.values(): sp.set_edgecolor(BORDER)
    ax_ctx.set_xticks([]); ax_ctx.set_yticks([])
    ax_ctx.set_title("AQI Context", color=TEXT,
                     fontsize=8.5, fontweight="bold", pad=6, loc="left")

    ref_vals   = [50, 100, 200, 300, 400]
    ref_labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]
    ref_cols   = [GOOD, SAT, MOD, POOR, VPOOR]

    for i, (rv, rl, rc) in enumerate(zip(ref_vals, ref_labels, ref_cols)):
        y = 0.85 - i * 0.155
        ax_ctx.add_patch(mpatches.FancyBboxPatch(
            (0.03, y - 0.065), 0.94, 0.115,
            transform=ax_ctx.transAxes, boxstyle="round,pad=0.01",
            facecolor="#13161ecc", edgecolor=rc+"44",
            linewidth=0.8, clip_on=False))
        fill_w = min(today_aqi / 500, 1.0) * 0.88
        ax_ctx.add_patch(mpatches.FancyBboxPatch(
            (0.05, y - 0.045), fill_w, 0.07,
            transform=ax_ctx.transAxes, boxstyle="round,pad=0.005",
            facecolor=aqi_col+"55", edgecolor="none", clip_on=False))
        ax_ctx.text(0.08, y, rl,
                    transform=ax_ctx.transAxes,
                    color=rc, fontsize=7, va="center", fontweight="bold")
        ax_ctx.text(0.92, y, str(rv),
                    transform=ax_ctx.transAxes,
                    color=SUBTEXT, fontsize=6.5, va="center", ha="right")

    today_pct = min(today_aqi / 500, 1.0)
    marker_x  = 0.05 + today_pct * 0.88
    ax_ctx.plot([marker_x, marker_x], [0, 0.88],
                color=aqi_col, linewidth=2.0,
                linestyle="-", alpha=0.9,
                transform=ax_ctx.transAxes)
    ax_ctx.text(marker_x, 0.10, f"You\n{int(today_aqi)}",
                transform=ax_ctx.transAxes, ha="center",
                color=aqi_col, fontsize=7, fontweight="bold")

    btn_hist = Button(ax_btn_hist, "Historical Context  ->",
                      color="#13161e", hovercolor=BORDER)
    btn_hist.label.set_color(ACCENT2)
    btn_hist.label.set_fontsize(8.5)
    btn_hist.label.set_fontweight("bold")

    def open_history(event):
        plt.close(fig)
        launch_history_dashboard(hist_df, today_aqi, today_cat, live_log_df)

    btn_hist.on_clicked(open_history)

    fig.text(0.02, 0.008,
             "VAYU  |  Air Quality Intelligence  |  Delhi",
             ha="left", color=ACCENT2, fontsize=7.5,
             fontweight="bold", fontfamily="monospace", alpha=0.9)

    fig.text(0.5, 0.008,
             f"Live AQI: {int(today_aqi)}  |  Source: WAQI + DPCC Delhi  |  "
             f"Drag slider to calculate personal PM2.5 exposure",
             ha="center", color=SUBTEXT, fontsize=7)

    # "Designed by Sajal" — styled signature
    fig.text(0.98, 0.008,
             "Designed by Sajal",
             ha="right", va="bottom",
             color=ACCENT, fontsize=8,
             fontweight="bold", fontstyle="italic",
             fontfamily="monospace", alpha=0.95)

    plt.show()



def launch_history_dashboard(hist_df, today_aqi, today_cat, live_log_df):

    monthly = get_monthly_summary(hist_df)
    counts  = get_category_counts(hist_df)
    summary = get_risk_summary(hist_df)

    fig2 = plt.figure(figsize=(22, 13), facecolor=BG)
    fig2.canvas.manager.set_window_title("VAYU  |  Historical Context  |  Jan-Mar 2025")

    if os.path.exists(BG_IMG):
        try:
            img = mpimg.imread(BG_IMG)
            ax_bg2 = fig2.add_axes([0, 0, 1, 1], zorder=-1)
            ax_bg2.imshow(img, aspect="auto", extent=[0,1,0,1],
                          alpha=0.10, zorder=-1)
            ax_bg2.set_axis_off()
        except: pass

    fig2.text(0.5, 0.975, "V  A  Y  U",
              ha="center", va="top", color=ACCENT2,
              fontsize=18, fontweight="bold", fontfamily="monospace")
    fig2.text(0.5, 0.950,
              "HISTORICAL CONTEXT  .  DELHI JAN-MAR 2025",
              ha="center", va="top", color=TEXT,
              fontsize=9.5, fontfamily="monospace")

    gs2 = gridspec.GridSpec(2, 3, figure=fig2,
                            hspace=0.50, wspace=0.32,
                            left=0.05, right=0.97,
                            top=0.905, bottom=0.10)

    ax_tl  = fig2.add_subplot(gs2[0, :])
    ax_mon = fig2.add_subplot(gs2[1, 0])
    ax_don = fig2.add_subplot(gs2[1, 1])
    ax_kpi = fig2.add_subplot(gs2[1, 2])
    ax_back= fig2.add_axes([0.44, 0.022, 0.12, 0.038], facecolor=PANEL)

    style_ax(ax_tl,
             title="AQI Timeline  --  Delhi Jan-Mar 2025  (historical reference)",
             ylabel="AQI")
    xs = hist_df["date"].values
    ys = hist_df["aqi"].values
    for i in range(len(hist_df)-1):
        col = aqi_color(ys[i])
        ax_tl.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]],
                   color=col, linewidth=1.5, zorder=3)
        ax_tl.fill_between([xs[i], xs[i+1]], [ys[i], ys[i+1]], 0,
                           color=col, alpha=0.12, zorder=1)
    ax_tl.plot(xs, hist_df["rolling_mean"].values, color=ACCENT2,
               linewidth=1.5, linestyle="--", alpha=0.7, label="7-day avg")
    spikes = hist_df[hist_df["is_spike"]]
    ax_tl.scatter(spikes["date"].values, spikes["aqi"].values,
                  color=ACCENT, s=50, zorder=5, marker="^", label="Spike")
    for lvl, lbl, col in [(300, "Very Poor", VPOOR), (200, "Moderate", MOD)]:
        ax_tl.axhline(lvl, color=col, linewidth=0.7, linestyle=":", alpha=0.5)
        ax_tl.text(xs[-1], lvl+5, lbl, color=col, fontsize=7, ha="right")
    ax_tl.axhline(today_aqi, color=ACCENT2, linewidth=1.2,
                  linestyle="-", alpha=0.9)
    ax_tl.text(xs[0], today_aqi+6,
               f"Today: {int(today_aqi)} ({today_cat})",
               color=ACCENT2, fontsize=8, fontweight="bold")
    for m in range(1, 4):
        try:
            sep = pd.Timestamp(year=2025, month=m, day=1)
            ax_tl.axvline(sep, color=BORDER, linewidth=0.6, alpha=0.5)
            ax_tl.text(sep, max(ys)*1.06, MONTHS_SHORT[m-1],
                       color=SUBTEXT, fontsize=7, ha="left")
        except: pass
    ax_tl.set_xlim(xs[0], xs[-1])
    ax_tl.set_ylim(0, max(ys)*1.15)
    ax_tl.tick_params(axis="x", labelbottom=False)
    ax_tl.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT,
                 fontsize=8, loc="upper right")

    style_ax(ax_mon, title="Monthly Average AQI", ylabel="Avg AQI")
    months = monthly["month"].tolist()
    means  = monthly["mean"].tolist()
    bars   = ax_mon.bar([m[:3] for m in months], means,
                        color=[aqi_color(v) for v in means],
                        width=0.6, edgecolor=BG, linewidth=0.8, alpha=0.9)
    for bar, val in zip(bars, means):
        ax_mon.text(bar.get_x()+bar.get_width()/2, bar.get_height()+4,
                    f"{val:.0f}", ha="center", va="bottom",
                    color=TEXT, fontsize=9, fontweight="bold")
    ax_mon.axhline(today_aqi, color=ACCENT2, linewidth=1.2,
                   linestyle="--", alpha=0.8, label=f"Today ({int(today_aqi)})")
    ax_mon.legend(facecolor=PANEL, edgecolor=BORDER, labelcolor=TEXT, fontsize=8)
    ax_mon.set_ylim(0, max(means)*1.25)
    ax_mon.tick_params(axis="x", labelcolor=TEXT, labelsize=9)
    ax_mon.grid(axis="x", visible=False)

    ax_don.set_facecolor("#13161ecc")
    for sp in ax_don.spines.values(): sp.set_visible(False)
    labels = [k for k, v in counts.items() if v > 0]
    values = [v for v in counts.values() if v > 0]
    ax_don.pie(values, colors=[CAT_COLORS[l] for l in labels],
               startangle=90, counterclock=False,
               wedgeprops=dict(width=0.45, edgecolor=BG, linewidth=1.5))
    ax_don.text(0, 0.08, f"{sum(values):.0f}", ha="center",
                color=TEXT, fontsize=18, fontweight="bold")
    ax_don.text(0, -0.18, "total days", ha="center", color=SUBTEXT, fontsize=8)
    patches = [mpatches.Patch(color=CAT_COLORS[l], label=f"{l} ({int(v)}d)")
               for l, v in zip(labels, values)]
    ax_don.legend(handles=patches, loc="lower center",
                  bbox_to_anchor=(0.5, -0.30), ncol=2,
                  facecolor=PANEL, edgecolor=BORDER,
                  labelcolor=TEXT, fontsize=7.5)
    ax_don.set_title("Category Breakdown  Jan-Mar 2025",
                     color=TEXT, fontsize=10, fontweight="bold",
                     pad=8, loc="left")

    ax_kpi.set_facecolor(BG)
    for sp in ax_kpi.spines.values(): sp.set_visible(False)
    ax_kpi.set_xticks([]); ax_kpi.set_yticks([])
    ax_kpi.set_title("Key Stats  Jan-Mar 2025", color=TEXT,
                     fontsize=10, fontweight="bold", pad=8, loc="left")
    kpis = [
        ("Avg AQI",        f"{summary['avg_aqi']}",                        aqi_color(summary["avg_aqi"])),
        ("Category",       summary["overall_cat"],                          aqi_color(summary["avg_aqi"])),
        ("Spike Events",   str(summary["spike_events"]),                    ACCENT),
        ("Risk Days >300", str(summary["high_risk_days"]),                  VPOOR),
        ("Worst Day",      f"{summary['worst_day']} ({summary['worst_aqi']})", SEVERE),
        ("Best Day",       f"{summary['best_day']} ({summary['best_aqi']})",   GOOD),
    ]
    cw, ch = 0.5, 1.0/3
    for idx, (lbl, val, col) in enumerate(kpis):
        r, c = divmod(idx, 2)
        x = c*cw + 0.02
        y = 1 - (r+1)*ch + 0.03
        ax_kpi.add_patch(mpatches.FancyBboxPatch(
            (x, y), cw-0.04, ch-0.06,
            transform=ax_kpi.transAxes, boxstyle="round,pad=0.01",
            linewidth=1, edgecolor=col+"55",
            facecolor=PANEL, clip_on=False))
        ax_kpi.text(x+(cw-0.04)/2, y+(ch-0.06)*0.72, lbl,
                    ha="center", va="center", transform=ax_kpi.transAxes,
                    color=SUBTEXT, fontsize=7.5)
        ax_kpi.text(x+(cw-0.04)/2, y+(ch-0.06)*0.28, val,
                    ha="center", va="center", transform=ax_kpi.transAxes,
                    color=col, fontsize=10, fontweight="bold")

    btn_back = Button(ax_back, "<- Back to Live",
                      color="#13161e", hovercolor=BORDER)
    btn_back.label.set_color(ACCENT2)
    btn_back.label.set_fontsize(9)
    btn_back.label.set_fontweight("bold")

    def go_back(event):
        plt.close(fig2)
        raw = _load_raw()
        raw["date"]     = pd.to_datetime(raw["date"])
        raw["date_str"] = raw["date"].astype(str).str[:10]
        today_s  = pd.Timestamp.now().strftime("%Y-%m-%d")
        t        = raw[raw["date_str"] == today_s]
        t_aqi    = float(t["aqi"].values[0])    if not t.empty else today_aqi
        t_cat    = str(t["category"].values[0]) if not t.empty else today_cat
        live_log = raw[raw["date"] >= pd.Timestamp("2025-04-01")].copy()
        h_df     = load_enriched()
        launch_main_dashboard(
            t_aqi, t_cat,
            pd.Timestamp.now().strftime("%d %b %Y"),
            h_df, live_log)

    btn_back.on_clicked(go_back)

    fig2.text(0.02, 0.008, "VAYU  |  Air Quality Intelligence",
              ha="left", color=ACCENT2, fontsize=7.5,
              fontweight="bold", fontfamily="monospace")
    fig2.text(0.98, 0.008, "Designed by Sajal",
              ha="right", va="bottom", color=ACCENT,
              fontsize=8, fontweight="bold",
              fontstyle="italic", fontfamily="monospace")

    plt.show()



def build_dashboard():
    init_db()
    raw_df = _load_raw()
    raw_df["date"]     = pd.to_datetime(raw_df["date"])
    raw_df["date_str"] = raw_df["date"].astype(str).str[:10]

    hist_df     = load_enriched()
    live_log_df = raw_df[raw_df["date"] >= pd.Timestamp("2025-04-01")].copy()

    today_date_s = pd.Timestamp.now().strftime("%Y-%m-%d")
    today_row    = raw_df[raw_df["date_str"] == today_date_s]

    if not today_row.empty:
        today_aqi = float(today_row["aqi"].values[0])
        today_cat = str(today_row["category"].values[0])
    else:
        latest    = raw_df.sort_values("date").iloc[-1]
        today_aqi = float(latest["aqi"])
        today_cat = str(latest["category"])
        print(f"[VAYU] No data for today -- using latest: "
              f"{latest['date'].strftime('%d %b')} AQI={today_aqi}")

    launch_main_dashboard(
        today_aqi, today_cat,
        pd.Timestamp.now().strftime("%d %b %Y"),
        hist_df, live_log_df)


build_dashboard()