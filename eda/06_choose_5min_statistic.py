r"""เลือกสถิติสำหรับสรุป PM2.5 รายวินาที -> ราย 5 นาที (mean / P50 / P75 / P90 / P95 / P99 / max)
ก่อนเทียบกับเกณฑ์ 55.5 µg/m³  ทั้งปี  (ตัด glitch > 1000 และ spike จากคนตาม exclusions.py)

เกณฑ์ที่ใช้ตัดสิน
 1. ความสอดคล้องกับ PM2.5 ภายนอกราย 5 นาที (Spearman) - feature เป็นค่าเฉลี่ย 5 นาที label ควรสัมพันธ์ด้วย
 2. ความไวต่อ spike สั้น ๆ: % ของช่วงที่เกินเกณฑ์ ที่ค่า mean ไม่เกิน (แปลว่าเกินเพราะไม่กี่วินาที)
 3. ความไวต่อ spike จากคน: % ช่วงที่เกินเกณฑ์ในวันที่ระบุ 08-11 น. (ก่อนตัด) เทียบกับวันอื่นช่วงเดียวกัน
 4. ความเสถียร: จำนวนครั้งที่สถานะ เกิน/ไม่เกิน สลับไปมาระหว่างช่วงติดกัน (flicker)
ผลลัพธ์: eda/outputs/stat_choice/"""
import glob, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
sys.path.insert(0, HERE)
from exclusions import human_spike_mask

SRC = r"E:\merged_daily"
WEATHER = os.path.join(HERE, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
OUT = os.path.join(HERE, "eda", "outputs", "stat_choice")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "pm25_5min_all_stats.csv")
THR, GLITCH = 55.5, 1000
QS = [0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99]
STATS = ["mean", "P50", "P75", "P80", "P85", "P90", "P95", "P99", "max"]

if not os.path.exists(CACHE):
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC, "merge_PM_Original_*.csv"))):
        d = pd.read_csv(f, usecols=["datetime", "PM2_5"], encoding="utf-8-sig")
        d["datetime"] = pd.to_datetime(d["datetime"], format="%d-%m-%Y-%H-%M-%S")
        d = d[d["PM2_5"] <= GLITCH]
        g = d.groupby(d["datetime"].dt.floor("5min"))["PM2_5"]
        a = g.agg(["mean", "max", "size"])
        q = g.quantile(QS).unstack()
        q.columns = [f"P{int(c * 100)}" for c in q.columns]
        parts.append(a.join(q))
        print(os.path.basename(f), flush=True)
    s = pd.concat(parts)
    s = s.groupby(level=0).first()  # กันกรณีช่วงซ้อนข้ามไฟล์
    s.index.name = "window_start"
    s.to_csv(CACHE, float_format="%.3f")
s = pd.read_csv(CACHE, parse_dates=["window_start"], index_col="window_start")
s = s[s["size"] >= 60]

w = pd.read_csv(WEATHER, usecols=["datetime", "out_pm25"])
w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M") - pd.Timedelta("5min")  # ป้ายปลายช่วง -> ต้นช่วง
w = w[~w.index.duplicated()]
s["out_pm25"] = w["out_pm25"].reindex(s.index).values

hmask = human_spike_mask(s.index).values
listed_morning = hmask
other_morning = (~pd.Series(s.index.normalize()).isin(list(__import__("exclusions").human_spike_days())).values) & \
                (s.index.strftime("%H:%M") >= "08:00") & (s.index.strftime("%H:%M") <= "11:00")

clean = s[~hmask]
rows = []
for k in STATS:
    x = clean[k]; ex = x > THR
    both = clean[[k, "out_pm25"]].dropna()
    flips = (ex.astype(int).diff().abs() == 1).sum()
    rows.append(dict(
        stat=k,
        n_windows=len(x), n_gt_55_5=int(ex.sum()), pct_gt=ex.mean() * 100,
        spearman_with_outdoor=both[k].corr(both["out_pm25"], method="spearman"),
        pearson_with_outdoor=both[k].corr(both["out_pm25"]),
        pct_exceed_only_due_to_short_spike=((ex & (clean["mean"] <= THR)).sum() / max(ex.sum(), 1) * 100),
        pct_exceed_when_outdoor_below_thr=((ex & (clean["out_pm25"] <= THR)).sum() / max(ex.sum(), 1) * 100),
        flicker_per_event=flips / 2 / max(ex.sum(), 1) * 12,  # จำนวนครั้งเปลี่ยนสถานะต่อ 1 ชม. ที่เกิน
        human_days_0811_pct_gt=(s.loc[listed_morning, k] > THR).mean() * 100,
        other_days_0811_pct_gt=(s.loc[other_morning, k] > THR).mean() * 100,
        median_value=x.median(),
    ))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "statistic_comparison.csv"), index=False, float_format="%.3f")
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
