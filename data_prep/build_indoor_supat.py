r"""
สร้างไฟล์ target: PM2.5 (P95) ภายในห้อง ราย 5 นาที
  python data_prep/build_indoor_supat.py          -> data/indoor_pm25_5min_p95.csv       (ห้อง supat)
  python data_prep/build_indoor_supat.py kndb     -> data/indoor_kndb_pm25_5min_p95.csv  (ห้อง KNDB)

ที่มา: F:\Lab67\ALL DATA\cleaned\ห้อง<ROOM>\YYYY-MM.csv  (รายวินาที: DateTime, Temperature, Humidity, PC01, PM25)
       supat: ช่วงเซนเซอร์ค้างต่ำ 26 ก.พ. - 9 มี.ค. 2026 ถูกตั้งเป็นค่าว่างไว้แล้ว
       KNDB : วันที่ 2025-12-20 (มีข้อมูล ~54 นาที) ถูกตั้งเป็นค่าว่างไว้แล้ว

ผลลัพธ์: ตารางครบทุก 5 นาที ช่วงเดียวกับ final_data (2025-05-01 00:05 .. 2026-06-01 00:00)
  datetime : ปลายช่วง 5 นาที (00:05 = ข้อมูล 00:00:00-00:04:59)
  P95      : เปอร์เซ็นไทล์ที่ 95 ของ PM2.5 รายวินาทีในช่วงนั้น

การทำความสะอาด (คัดตั้งแต่ตอนสร้างไฟล์)
  - ค่ารายวินาที > 1000 = glitch ตัดทิ้ง
  - ช่วง 5 นาทีที่มีข้อมูล < 60 วินาที -> ค่าว่าง
  - P95 > 500 -> ค่าว่าง
  - ช่วงที่ไม่มีข้อมูลเลย -> ค่าว่าง (ยังมีแถวอยู่ ไม่ข้ามแถว)
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
ROOMS = {   # ชื่อห้อง: (โฟลเดอร์ใน cleaned, ไฟล์ผลลัพธ์)
    "supat": ("ห้องsupat", "indoor_pm25_5min_p95.csv"),
    "kndb":  ("ห้องKNDB", "indoor_kndb_pm25_5min_p95.csv"),
}
ROOM = sys.argv[1].lower() if len(sys.argv) > 1 else "supat"
SRC_DIR = os.path.join(ROOT, "..", "cleaned", ROOMS[ROOM][0])
OUT_FILE = os.path.join(ROOT, "data", ROOMS[ROOM][1])

START, END = "2025-05-01 00:05", "2026-06-01 00:00"   # ให้ตรงกับ final_data
GLITCH, MAX_5MIN, MIN_SECONDS = 1000, 500, 60


def aggregate_one_month(path):
    d = pd.read_csv(path, usecols=["DateTime", "PM25"], parse_dates=["DateTime"])
    d.loc[d["PM25"] > GLITCH, "PM25"] = np.nan
    d = d.dropna(subset=["PM25"])
    g = d.groupby(d["DateTime"].dt.floor("5min"))["PM25"]
    out = pd.DataFrame({"size": g.size(), "P95": g.quantile(0.95)})
    out.index = out.index + pd.Timedelta("5min")     # ต้นช่วง -> ปลายช่วง
    return out


def main():
    files = sorted(glob.glob(os.path.join(SRC_DIR, "*.csv")))
    parts = []
    for i, f in enumerate(files, 1):
        parts.append(aggregate_one_month(f))
        print(f"  [{i}/{len(files)}] {os.path.basename(f)}", flush=True)
    df = pd.concat(parts)
    df = df.groupby(level=0).first()                 # ช่วงที่คร่อมรอยต่อเดือน

    p95 = df["P95"].where(df["size"] >= MIN_SECONDS)
    p95[p95 > MAX_5MIN] = np.nan
    grid = pd.date_range(START, END, freq="5min", name="datetime")
    out = p95.reindex(grid).to_frame("P95")
    out.to_csv(OUT_FILE, float_format="%.3f")

    print(f"\nบันทึก {OUT_FILE}")
    print(f"แถว {len(out)}  ({out.index[0]} .. {out.index[-1]})  มีค่า {out['P95'].notna().sum()} แถว")
    print(out["P95"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
