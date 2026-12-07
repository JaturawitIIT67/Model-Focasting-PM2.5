r"""
หาช่วงที่ฝุ่นในห้อง KNDB สูงผิดปกติ (ยังไม่ได้ตัดหรือแก้ข้อมูล แค่ทำรายการ)
  1) ยอดสั้น (น่าจะเป็นเซนเซอร์): สูงกว่าค่ามัธยฐาน ±30 นาทีรอบข้าง > 1.8 เท่า และสูงกว่า > 20 µg/m³ ยาว <= 3 จุด (15 นาที)
  2) ช่วงฝุ่นสูงยาว: P95 > 55.5 ต่อเนื่อง >= 12 จุด (1 ชม.) พร้อมค่าเฉลี่ยฝุ่นนอกช่วงเดียวกัน

  python KNDB_Interpolate/find_spikes.py   -> KNDB_Interpolate/spikes_short.csv, spikes_long.csv, spikes_by_day.csv
  อ่านข้อมูลจาก model_supat/data/
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
RATIO, DIFF, MAX_LEN = 1.8, 20, 3        # เกณฑ์ยอดสั้น (ให้ตรงกับ interpolate_kndb.py)
HIGH, MIN_LONG = 55.5, 12                # เกณฑ์ช่วงฝุ่นสูงยาว


def episodes(mask):
    g = (mask != mask.shift()).cumsum()[mask]
    return [idx for _, idx in g.groupby(g).groups.items()]


def main():
    y = pd.read_csv(os.path.join(DATA, "indoor_kndb_pm25_5min_p95.csv"),
                    parse_dates=["datetime"], index_col="datetime")["P95"]
    x = pd.read_csv(os.path.join(DATA, "final_data.csv"),
                    parse_dates=["datetime"], index_col="datetime")["out_pm25_p95"].reindex(y.index)

    base = y.rolling(13, center=True, min_periods=6).median()
    spike = ((y > RATIO * base) & (y - base > DIFF)).fillna(False)
    short = []
    for idx in episodes(spike):
        if len(idx) <= MAX_LEN:
            short.append({"start": idx[0], "end": idx[-1], "n_steps": len(idx),
                          "max_P95": y[idx].max(), "baseline_median": base[idx].median(),
                          "outdoor_mean": x[idx].mean()})
    short = pd.DataFrame(short)

    long_ = []
    for idx in episodes((y > HIGH).fillna(False)):
        if len(idx) >= MIN_LONG:
            long_.append({"start": idx[0], "end": idx[-1], "hours": len(idx) * 5 / 60,
                          "max_P95": y[idx].max(), "indoor_mean": y[idx].mean(),
                          "outdoor_mean": x[idx].mean()})
    long_ = pd.DataFrame(long_)
    long_["outdoor_low"] = long_["outdoor_mean"] < HIGH / 2      # ฝุ่นนอกต่ำ แต่ในห้องสูง -> น่าสงสัย

    day = pd.DataFrame({
        "short_spikes": short.groupby(short["start"].dt.date).size(),
        "short_max": short.groupby(short["start"].dt.date)["max_P95"].max(),
        "long_hours": long_.groupby(long_["start"].dt.date)["hours"].sum(),
        "long_max": long_.groupby(long_["start"].dt.date)["max_P95"].max(),
    }).rename_axis("date")

    for name, df in [("spikes_short.csv", short), ("spikes_long.csv", long_)]:
        df.to_csv(os.path.join(HERE, name), index=False, float_format="%.1f")
    day.to_csv(os.path.join(HERE, "spikes_by_day.csv"), float_format="%.1f")

    print(f"ยอดสั้น {len(short)} ครั้ง ใน {short['start'].dt.date.nunique()} วัน")
    print(short.groupby(short["start"].dt.to_period("M")).size().rename("ครั้ง").to_string())
    print(f"\nช่วงฝุ่นสูงยาว {len(long_)} ช่วง")
    print(long_.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
