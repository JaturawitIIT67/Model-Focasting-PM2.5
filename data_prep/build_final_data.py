r"""
สร้าง data/final_data.csv : ข้อมูลภายนอกราย 5 นาที (input ของโมเดล)

ที่มาของข้อมูล
  - PM2.5 (P95), อุณหภูมิ, ความชื้น ภายนอก  <- model_supat\merged_daily (เซนเซอร์ภายนอก รายวินาที)
  - ความกดอากาศ, ความเร็วลม, ทิศทางลม, ฝน  <- F:\Lab67\ALL DATA\meteorology\WEATHER_AND_PM_FINAL_2025_2026 (1).csv

ช่วงเวลา: 2025-05-01 00:05 .. 2026-06-01 00:00 (ครบทุก 5 นาที ช่วงที่ไม่มีข้อมูลเป็นช่องว่าง)
ป้ายเวลา = ปลายช่วง 5 นาที (เช่น 00:05 = ข้อมูล 00:00:00-00:04:59) ให้ตรงกับสถานีอุตุฯ

การทำความสะอาด (คัดตั้งแต่ตอนสร้างไฟล์)
  - ค่า PM2.5 รายวินาที > 1000 = glitch ตัดทิ้ง
  - ช่วง 5 นาทีที่มีข้อมูล < 60 วินาที -> out_pm25_p95, out_temp, out_humid เป็นค่าว่าง
  - P95 ราย 5 นาที > 500 -> ค่าว่าง
"""
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat

OUTDOOR_DIR = os.path.join(ROOT, "merged_daily")
WEATHER_FILE = os.path.join(ROOT, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
OUT_FILE = os.path.join(ROOT, "data", "final_data.csv")

START, END = "2025-05-01 00:05", "2026-06-01 00:00"   # ปลายช่วง 5 นาที: พ.ค. 2025 .. พ.ค. 2026
GLITCH, MAX_5MIN, MIN_SECONDS = 1000, 500, 60
COLUMNS = ["out_pm25_p95", "out_temp", "out_humid", "Bar", "Wind_Speed", "Wind_Dir", "Rain"]


def aggregate_one_day(path):
    """ข้อมูลรายวินาที 1 วัน -> สถิติราย 5 นาที (ป้ายเวลา = ต้นช่วง)"""
    d = pd.read_csv(path, usecols=["datetime", "PM2_5", "temperature", "humidity"], encoding="utf-8-sig")
    d["datetime"] = pd.to_datetime(d["datetime"], format="%d-%m-%Y-%H-%M-%S")
    d.loc[d["PM2_5"] > GLITCH, "PM2_5"] = np.nan
    g = d.groupby(d["datetime"].dt.floor("5min"))
    return pd.DataFrame({
        "n_seconds": g.size(),
        "out_pm25_p95": g["PM2_5"].quantile(0.95),
        "out_temp": g["temperature"].mean(),
        "out_humid": g["humidity"].mean(),
    })


def load_outdoor():
    files = sorted(glob.glob(os.path.join(OUTDOOR_DIR, "merge_PM_Original_*.csv")))
    parts = []
    for i, f in enumerate(files, 1):
        parts.append(aggregate_one_day(f))
        print(f"  [{i}/{len(files)}] {os.path.basename(f)}", flush=True)
    s = pd.concat(parts)
    s = s.groupby(level=0).first()                   # กันกรณีช่วงเดียวกันอยู่ 2 ไฟล์
    s.index = s.index + pd.Timedelta("5min")         # ต้นช่วง -> ปลายช่วง

    s.loc[s["n_seconds"] < MIN_SECONDS, ["out_pm25_p95", "out_temp", "out_humid"]] = np.nan
    s.loc[s["out_pm25_p95"] > MAX_5MIN, "out_pm25_p95"] = np.nan
    return s.drop(columns="n_seconds")


def load_weather():
    w = pd.read_csv(WEATHER_FILE, usecols=["datetime", "Bar", "Wind_Speed", "Wind_Dir", "Rain"])
    w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M")
    return w[~w.index.duplicated()].sort_index()


def main():
    grid = pd.date_range(START, END, freq="5min", name="datetime")
    print("อ่านข้อมูลภายนอก (merged_daily) ...")
    outdoor = load_outdoor().reindex(grid)
    print("อ่านข้อมูลอากาศ (meteorology) ...")
    weather = load_weather().reindex(grid)

    df = pd.concat([outdoor, weather], axis=1)[COLUMNS]
    df.to_csv(OUT_FILE, float_format="%.3f")

    print(f"\nบันทึก {OUT_FILE}")
    print(f"แถว {len(df)}  ({df.index[0]} .. {df.index[-1]})")
    print("สัดส่วนค่าว่างแต่ละคอลัมน์ (%):")
    print((df.isna().mean() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
