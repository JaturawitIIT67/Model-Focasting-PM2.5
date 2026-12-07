r"""รวมข้อมูลในห้อง supat (E:\merged_daily, รายวินาที) เป็นค่าเฉลี่ยราย 5 นาที
เก็บเฉพาะ PM2.5, temperature, humidity  -> data/indoor_supat_5min.csv
ป้ายเวลา = ปลายช่วง (เช่น 00:05 = เฉลี่ย 00:00:00-00:04:59) ให้ตรงกับสถานีอุตุฯ Davis"""
import glob, os
import pandas as pd

SRC = r"E:\merged_daily"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "indoor_supat_5min.csv")
parts = []
for f in sorted(glob.glob(os.path.join(SRC, "merge_PM_Original_*.csv"))):
    d = pd.read_csv(f, usecols=["datetime", "humidity", "temperature", "PM2_5"], encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"], format="%d-%m-%Y-%H-%M-%S")
    g = d.set_index("datetime").resample("5min", label="right", closed="left")
    a = g.mean()
    a["n_sec"] = g.size()
    parts.append(a[a["n_sec"] > 0])
    print(os.path.basename(f), len(d))
df = pd.concat(parts).sort_index()
df = df.groupby(level=0).agg({"humidity": "mean", "temperature": "mean", "PM2_5": "mean", "n_sec": "sum"})
df.rename(columns={"humidity": "in_hum", "temperature": "in_temp", "PM2_5": "in_pm25"}).to_csv(OUT)
print("saved", OUT, len(df))
