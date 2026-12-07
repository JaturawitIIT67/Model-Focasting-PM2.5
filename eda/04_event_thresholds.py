r"""เปรียบเทียบนิยาม "เหตุการณ์ PM2.5 ในห้อง supat ระดับรุนแรง" หลายแบบ
- เกณฑ์ค่าคงที่: 37.5, 55.5, 75 µg/m³
- เกณฑ์เปอร์เซ็นไทล์ของ PM2.5 ในห้อง: P90, P95, P97.5, P99
- ช่วงเฉลี่ยเคลื่อนที่ (ย้อนหลัง): 15 นาที, 1 ชม., 3 ชม.
- เหตุการณ์ = เกินเกณฑ์ต่อเนื่อง >= MIN_DUR, ถ้าตกต่ำกว่าเกณฑ์ไม่เกิน MERGE_GAP แล้วกลับขึ้นใหม่ นับเป็นเหตุการณ์เดียว
ผลลัพธ์: eda/outputs/events/"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
WEATHER = os.path.join(HERE, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
INDOOR = os.path.join(HERE, "data", "indoor_supat_5min.csv")
OUT = os.path.join(HERE, "eda", "outputs", "events")
os.makedirs(OUT, exist_ok=True)
STEP = 5                     # นาที
MERGE_GAP = 30               # นาที
MIN_DURS = [30, 60, 120]     # นาที
WINDOWS = {"15min": 3, "1h": 12, "3h": 36}  # จำนวนช่วง 5 นาที
FIXED = [37.5, 55.5, 75.0]
PCTS = [90, 95, 97.5, 99]
EXCLUDE_HUMAN_SPIKES = True  # ตัด spike จากคนในห้อง (exclusions.py)
DROP_PERIOD = None  # เช่น ("2026-02-26", "2026-03-10") ถ้าตัดสินใจตัดช่วงเซนเซอร์มีปัญหา

BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.6, "font.size": 10, "legend.frameon": False})

# ---------- load ----------
ind = pd.read_csv(INDOOR, parse_dates=["datetime"], index_col="datetime")
ind = ind[ind["n_sec"] >= 60]
ind.loc[ind["in_pm25"] > 500, "in_pm25"] = np.nan
w = pd.read_csv(WEATHER, usecols=["datetime", "out_pm25"])
w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M")
w = w[~w.index.duplicated()]
grid = pd.date_range("2025-05-01 00:05", "2026-05-01 00:00", freq="5min")
d = ind[["in_pm25"]].reindex(grid).join(w.reindex(grid))
if DROP_PERIOD:
    d.loc[DROP_PERIOD[0]:DROP_PERIOD[1], "in_pm25"] = np.nan
if EXCLUDE_HUMAN_SPIKES:
    import sys; sys.path.insert(0, HERE)
    from exclusions import human_spike_mask
    hm_mask = human_spike_mask(d.index).values
    print(f"human-spike exclusion: {int((hm_mask & d['in_pm25'].notna().values).sum())} five-minute rows set to NaN")
    d.loc[hm_mask, "in_pm25"] = np.nan

roll = {k: d.rolling(n, min_periods=max(1, n // 2)).mean() for k, n in WINDOWS.items()}


def find_events(series, thr, min_dur):
    """คืน DataFrame ของเหตุการณ์ (start, end, duration_h, peak) จากอนุกรมค่าเฉลี่ยเคลื่อนที่"""
    above = (series > thr).astype("Int8").where(series.notna())
    s = above.fillna(0).astype(int)
    # เติมช่องว่างสั้น <= MERGE_GAP ระหว่างช่วงที่เกิน
    gap = MERGE_GAP // STEP
    run_id = (s != s.shift()).cumsum()
    runs = s.groupby(run_id).agg(["first", "size"])
    runs["start"] = s.groupby(run_id).apply(lambda x: x.index[0])
    fill = runs[(runs["first"] == 0) & (runs["size"] <= gap)].index
    inner = runs.index[1:-1]
    for rid in fill.intersection(inner):
        s[run_id == rid] = 1
    run_id = (s != s.shift()).cumsum()
    ev = []
    for rid, g in s.groupby(run_id):
        if g.iloc[0] == 1 and len(g) * STEP >= min_dur:
            seg = series.loc[g.index]
            ev.append(dict(start=g.index[0], end=g.index[-1], duration_h=len(g) * STEP / 60,
                           peak=seg.max(), mean=seg.mean()))
    return pd.DataFrame(ev, columns=["start", "end", "duration_h", "peak", "mean"]), s


rows, ev_store = [], {}
for win, r in roll.items():
    pct_vals = {f"P{p:g}": np.nanpercentile(r["in_pm25"], p) for p in PCTS}
    thresholds = {f"{t:g}": t for t in FIXED} | pct_vals
    for name, thr in thresholds.items():
        for md in MIN_DURS:
            ev, flag = find_events(r["in_pm25"], thr, md)
            valid = r["in_pm25"].notna()
            st = ev["start"] if len(ev) else pd.Series(dtype="datetime64[ns]")
            # ระหว่างเหตุการณ์: ภายนอกก็เกินเกณฑ์ด้วยไหม / ในห้องสูงกว่าภายนอกไหม
            in_ev = flag.astype(bool) & valid
            x = r.loc[in_ev]
            rows.append(dict(
                window=win, threshold=name, thr_value=round(thr, 2), min_dur_min=md,
                pct_time_flagged=in_ev.sum() / valid.sum() * 100, n_events=len(ev),
                events_per_month=len(ev) / 12, median_dur_h=ev["duration_h"].median() if len(ev) else np.nan,
                max_dur_h=ev["duration_h"].max() if len(ev) else np.nan,
                median_peak=ev["peak"].median() if len(ev) else np.nan,
                pct_evening_start_17_02=(st.dt.hour.isin([17, 18, 19, 20, 21, 22, 23, 0, 1, 2]).mean() * 100) if len(ev) else np.nan,
                pct_dry_season_NovApr=(st.dt.month.isin([11, 12, 1, 2, 3, 4]).mean() * 100) if len(ev) else np.nan,
                pct_time_out_also_above=(x["out_pm25"] > thr).mean() * 100 if len(x) else np.nan,
                pct_time_in_gt_out=(x["in_pm25"] > x["out_pm25"]).mean() * 100 if len(x) else np.nan,
                n_months_with_event=st.dt.to_period("M").nunique() if len(ev) else 0,
            ))
            ev_store[(win, name, md)] = ev

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "threshold_comparison_all.csv"), index=False, float_format="%.2f")
main = res[(res["window"] == "1h") & (res["min_dur_min"] == 60)].drop(columns=["window", "min_dur_min"])
main.to_csv(os.path.join(OUT, "threshold_comparison_1h_min60.csv"), index=False, float_format="%.2f")
pd.set_option("display.width", 250)
print("=== 1h rolling mean, min duration 60 min ===")
print(main.round(1).to_string(index=False))
print("\n=== sensitivity: n_events by window x min_dur ===")
print(res.pivot_table(index="threshold", columns=["window", "min_dur_min"], values="n_events", sort=False).to_string())

# ---------- event lists สำหรับนิยามหลัก ----------
for name in ["37.5", "55.5", "75", "P95"]:
    ev = ev_store[("1h", name, 60)].copy()
    ev["out_pm25_mean"] = [roll["1h"].loc[s:e, "out_pm25"].mean() for s, e in zip(ev["start"], ev["end"])]
    ev["source_hint"] = np.where(ev["out_pm25_mean"] >= ev["mean"] * 0.8, "outdoor-driven", "indoor-dominant")
    ev.to_csv(os.path.join(OUT, f"events_1h_min60_thr{name}.csv"), index=False, float_format="%.2f")
    print(f"thr {name}: source_hint ->", ev["source_hint"].value_counts().to_dict())

# ---------- figures ----------
# 1) จำนวนเหตุการณ์ตามเกณฑ์ / ช่วงเฉลี่ย
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
order = (res[(res["window"] == "1h") & (res["min_dur_min"] == 60)]
         .sort_values("thr_value")["threshold"].tolist())  # เรียงตามค่าเกณฑ์จริง
for win, col in zip(WINDOWS, [AQUA, BLUE, VIOLET]):
    s = res[(res["window"] == win) & (res["min_dur_min"] == 60)].set_index("threshold").loc[order]
    axes[0].plot(range(len(order)), s["n_events"], marker="o", ms=7, color=col, label=f"{win} mean", mec=SURF, mew=2)
    axes[1].plot(range(len(order)), s["pct_time_flagged"], marker="o", ms=7, color=col, label=f"{win} mean", mec=SURF, mew=2)
th1h = res[(res["window"] == "1h") & (res["min_dur_min"] == 60)].set_index("threshold").loc[order, "thr_value"]
labels = [f"{o}\n({v:.0f})" if o.startswith("P") else o for o, v in zip(order, th1h)]
for ax in axes:
    ax.set_xticks(range(len(order)), labels); ax.legend(); ax.set_xlabel("Threshold, sorted by value (percentile value shown for 1h mean)")
axes[0].set_ylabel("Number of events (≥ 60 min)"); axes[0].set_title("Event count by definition", loc="left")
axes[1].set_ylabel("% of time flagged"); axes[1].set_title("Share of time in event (class balance)", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e1_event_count_by_threshold.png"), dpi=130); plt.close(fig)

# 2) heatmap เดือน x ชั่วโมง ของ % เวลาที่เกิน 55.5 (1h mean)
r1 = roll["1h"]["in_pm25"]
for thr_name, thr in [("55.5", 55.5)]:
    m = (r1 > thr).astype(float).where(r1.notna())
    hm = m.groupby([m.index.to_period("M"), m.index.hour]).mean().unstack() * 100
    hm = hm.loc[hm.index < pd.Period("2026-05", "M")]
    fig, ax = plt.subplots(figsize=(12, 5))
    im = ax.imshow(hm.values, aspect="auto", cmap="Blues", vmin=0)
    ax.set_yticks(range(len(hm)), hm.index.strftime("%b %y")); ax.set_xticks(range(0, 24), range(24))
    ax.grid(False); ax.set_xlabel("Hour of day")
    fig.colorbar(im, ax=ax, label=f"% of time indoor 1h-mean > {thr_name}")
    ax.set_title(f"When do severe events happen? (indoor PM2.5 1h mean > {thr_name} µg/m³)", loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"fig_e2_month_hour_heatmap_{thr_name}.png"), dpi=130); plt.close(fig)

# 3) timeline รายวัน: max 1h mean + เกณฑ์
daily_max = r1.resample("D").max()
fig, ax = plt.subplots(figsize=(14, 4.6))
ax.bar(daily_max.index, daily_max.values, width=1, color=BLUE, label="Daily max of indoor 1h mean")
for (lab, v), col in zip([("37.5", 37.5), ("55.5", 55.5), ("75", 75), ("P95", th1h["P95"]), ("P99", th1h["P99"])],
                         [AQUA, ORANGE, "#e34948", VIOLET, MAG]):
    ax.axhline(v, color=col, lw=1.4, ls="--" if lab.startswith("P") else "-")
    ax.text(daily_max.index[-1], v, f" {lab} ({v:.0f})", va="center", fontsize=8, color=INK2)
ax.set_ylabel("PM2.5 (µg/m³)"); ax.set_ylim(0, min(250, daily_max.max() * 1.05))
ax.set_title("Daily peak of indoor PM2.5 (1h mean) vs thresholds", loc="left"); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e3_daily_peak_vs_thresholds.png"), dpi=130); plt.close(fig)
print("saved to", OUT)
