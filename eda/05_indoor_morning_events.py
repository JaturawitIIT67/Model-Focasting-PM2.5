r"""เหตุการณ์ที่เกิดจากกิจกรรมภายในห้อง supat ช่วงเช้า 09:00-10:00 (วันที่ผู้ใช้ระบุ)
ดึงข้อมูลรายวินาทีจาก E:\merged_daily -> สรุปเป็นช่วง 5 นาที (mean, P50, P75, P90, P95, P99, max)
แล้วนับว่าเกินเกณฑ์ 55.5 µg/m³ กี่ช่วง เทียบกับวันอื่น (ไม่อยู่ในรายการ) ช่วงเวลาเดียวกัน
ผลลัพธ์: eda/outputs/indoor_morning/"""
import glob, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
SRC = r"E:\merged_daily"
WEATHER = os.path.join(HERE, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
OUT = os.path.join(HERE, "eda", "outputs", "indoor_morning")
os.makedirs(OUT, exist_ok=True)
THR = 55.5
H0, H1 = "09:00:00", "09:59:59"
GLITCH = 1000  # ค่ารายวินาทีที่เกินนี้ถือว่าเป็น glitch ของเซนเซอร์ (ตัดทิ้ง)

# ---------- วันที่ผู้ใช้ระบุ (เดือน-ปี/วัน-วัน-...) ----------
EVENT_DAYS_TEXT = """
5-2025/11-12-16-23-27-28-29
6-2025/5-6-9-10-11-12-13-16-17-25-30
7-2025/1-2-3-9-16-17-22-24-29-30-31
8-2025/1-5-7-15-19-20-21-22-25-26-28
9-2025/-2-3-4-5-9-10-11-12-17-22-30
10-2025/1-2-6-7-9-10-14-16-17-20-21-22-24-28-29-30-31
11-2025/3-4-10-26-27-28
12-2025/1-4-8-11-16-24-25-30
1-2026/7-8-12-14-16-22-23-30
2-2026/-2-9-13-17-18-19-20-23-24-25
3-2026/11-12-13-17-18-23-24-25-26-30-31
4-2026/-1-2-7-8-9-10-16-20-21-22-23-24-27-28-29-30
"""
event_days = set()
for line in EVENT_DAYS_TEXT.strip().splitlines():
    my, days = line.split("/")
    m, y = map(int, my.split("-"))
    for dd in re.findall(r"\d+", days):
        event_days.add(pd.Timestamp(y, m, int(dd)))
print("event days listed:", len(event_days))

STATS = {"mean": np.mean, "P50": lambda x: np.percentile(x, 50), "P75": lambda x: np.percentile(x, 75),
         "P90": lambda x: np.percentile(x, 90), "P95": lambda x: np.percentile(x, 95),
         "P99": lambda x: np.percentile(x, 99), "max": np.max}

# ---------- อ่านรายวินาที 09:00-09:59 ทุกวัน ----------
rows, n_glitch, missing_files = [], 0, []
files = {pd.to_datetime(os.path.basename(f)[18:28], format="%d-%m-%Y"): f
         for f in glob.glob(os.path.join(SRC, "merge_PM_Original_*.csv"))}
for day in sorted(event_days - set(files)):
    missing_files.append(day.date())
for day, f in sorted(files.items()):
    d = pd.read_csv(f, usecols=["datetime", "PM2_5"], encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"], format="%d-%m-%Y-%H-%M-%S")
    d = d.set_index("datetime").between_time(H0, H1)
    if d.empty:
        continue
    g = d["PM2_5"] > GLITCH
    n_glitch += int(g.sum())
    d = d[~g]
    for t0, seg in d.groupby(d.index.floor("5min"))["PM2_5"]:
        if len(seg) < 30:  # ต้องมีอย่างน้อย 30 วินาทีใน 5 นาที
            continue
        x = seg.values
        r = {"day": t0.normalize(), "window_start": t0, "n_sec": len(x)}
        r.update({k: fn(x) for k, fn in STATS.items()})
        rows.append(r)
df = pd.DataFrame(rows)
df["listed_event_day"] = df["day"].isin(event_days)
print("listed days without data file:", missing_files)
print("listed days with 09-10 data:", df.loc[df.listed_event_day, "day"].nunique(),
      "| other days:", df.loc[~df.listed_event_day, "day"].nunique(), "| glitch seconds removed:", n_glitch)

# ภายนอก (5 นาที, ป้ายเวลา = ปลายช่วง -> เลื่อนเป็นต้นช่วง)
w = pd.read_csv(WEATHER, usecols=["datetime", "out_pm25"])
w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M") - pd.Timedelta("5min")
w = w[~w.index.duplicated()]
df["out_pm25"] = w["out_pm25"].reindex(df["window_start"]).values
df.to_csv(os.path.join(OUT, "morning_0900_1000_5min_stats_all_days.csv"), index=False, float_format="%.2f")

# ---------- สรุป ----------
def summarize(sub, label):
    out = {}
    for k in STATS:
        out[k] = {
            "group": label, "stat": k,
            "n_windows": len(sub),
            "n_windows_gt_thr": int((sub[k] > THR).sum()),
            "pct_windows_gt_thr": (sub[k] > THR).mean() * 100,
            "n_days_any_window_gt_thr": sub.loc[sub[k] > THR, "day"].nunique(),
            "n_days": sub["day"].nunique(),
            "median": sub[k].median(), "P90_of_windows": sub[k].quantile(.9), "max": sub[k].max(),
        }
    return pd.DataFrame(out.values())

summ = pd.concat([summarize(df[df.listed_event_day], "listed indoor-event days"),
                  summarize(df[~df.listed_event_day], "other days")])
summ["pct_days_any_window_gt_thr"] = summ["n_days_any_window_gt_thr"] / summ["n_days"] * 100
summ.to_csv(os.path.join(OUT, "summary_by_stat.csv"), index=False, float_format="%.2f")
pd.set_option("display.width", 220)
print(summ.round(1).to_string(index=False))

# ต่อวัน (เฉพาะวันที่ระบุ)
ev = df[df.listed_event_day]
per_day = ev.groupby("day").agg(
    n_windows=("mean", "size"),
    windows_mean_gt=("mean", lambda s: int((s > THR).sum())),
    windows_P95_gt=("P95", lambda s: int((s > THR).sum())),
    windows_max_gt=("max", lambda s: int((s > THR).sum())),
    peak_5min_mean=("mean", "max"), peak_P95=("P95", "max"), peak_1s=("max", "max"),
    mean_0910=("mean", "mean"), out_pm25_mean=("out_pm25", "mean"))
per_day["exceeds_by_mean"] = per_day["windows_mean_gt"] > 0
per_day.to_csv(os.path.join(OUT, "per_listed_day.csv"), float_format="%.2f")
print("\nper listed day (head):\n", per_day.round(1).head(15).to_string())
print("\nlisted days where 5-min MEAN never exceeds 55.5:", int((~per_day.exceeds_by_mean).sum()), "of", len(per_day))
print("listed days where 1-s MAX never exceeds 55.5:", int((per_day.windows_max_gt == 0).sum()))
print("\ndistribution of peak 5-min mean on listed days:\n", per_day["peak_5min_mean"].describe(percentiles=[.1, .25, .5, .75, .9]).round(1))

# 5 นาทีไหนของชั่วโมงที่เกินบ่อย
by_slot = ev.groupby(ev["window_start"].dt.strftime("%H:%M"))[list(STATS)].apply(lambda g: (g > THR).mean() * 100)
by_slot.to_csv(os.path.join(OUT, "pct_gt_thr_by_5min_slot_listed_days.csv"), float_format="%.1f")
print("\n% windows > 55.5 by slot (listed days):\n", by_slot.round(0).to_string())

# ---------- figures ----------
BLUE, ORANGE, INK2, GRID, SURF = "#2a78d6", "#eb6834", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "axes.grid": True,
                     "grid.color": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "font.size": 10, "xtick.color": INK2, "ytick.color": INK2})
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
s = summ.set_index(["group", "stat"])["pct_windows_gt_thr"].unstack(0).loc[list(STATS)]
x = np.arange(len(s)); bw = .38
axes[0].bar(x - bw / 2, s["listed indoor-event days"], bw, color=ORANGE, label="Listed indoor-event days")
axes[0].bar(x + bw / 2, s["other days"], bw, color=BLUE, label="Other days")
for xi, v in zip(x, s["listed indoor-event days"]): axes[0].text(xi - bw / 2, v + .5, f"{v:.0f}%", ha="center", fontsize=8, color=INK2)
axes[0].set_xticks(x, s.index); axes[0].set_ylabel("% of 5-min windows > 55.5 µg/m³")
axes[0].set_title("09:00–10:00: share of 5-min windows above 55.5, by summary statistic", loc="left"); axes[0].legend()
for grp, col in [("listed indoor-event days", ORANGE), ("other days", BLUE)]:
    v = df.loc[df.listed_event_day == (grp != "other days"), "mean"].clip(upper=300)
    axes[1].hist(v, bins=np.arange(0, 305, 5), color=col, alpha=.6, label=grp.capitalize(), density=True)
axes[1].axvline(THR, color="#e34948", lw=1.5); axes[1].text(THR + 3, axes[1].get_ylim()[1] * .9, "55.5", color="#e34948")
axes[1].set_xlabel("5-min mean PM2.5 (µg/m³, clipped at 300)"); axes[1].set_ylabel("density")
axes[1].set_title("Distribution of 5-min mean, 09:00–10:00", loc="left"); axes[1].legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_m1_share_above_threshold.png"), dpi=130); plt.close(fig)

# โปรไฟล์ราย 5 นาทีเฉลี่ยของวันที่ระบุ vs วันอื่น
prof = df.groupby([df["window_start"].dt.strftime("%H:%M"), "listed_event_day"])[["mean", "P95", "out_pm25"]].median().unstack()
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(prof.index, prof[("mean", True)], color=ORANGE, marker="o", label="Indoor 5-min mean – listed days (median)")
ax.plot(prof.index, prof[("P95", True)], color=ORANGE, ls="--", marker="o", ms=4, label="Indoor 5-min P95 – listed days (median)")
ax.plot(prof.index, prof[("mean", False)], color=BLUE, marker="o", label="Indoor 5-min mean – other days (median)")
ax.plot(prof.index, prof[("out_pm25", True)], color=INK2, lw=1, label="Outdoor – listed days (median)")
ax.axhline(THR, color="#e34948", lw=1.2); ax.set_ylabel("PM2.5 (µg/m³)"); ax.legend(fontsize=8)
ax.set_title("09:00–10:00 profile (median across days)", loc="left")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_m2_profile_0900_1000.png"), dpi=130); plt.close(fig)
print("saved to", OUT)
