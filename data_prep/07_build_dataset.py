r"""สร้างชุดข้อมูล regression: ทำนาย PM2.5 ในห้อง supat ล่วงหน้า 1 ชม. จากข้อมูลภายนอกอย่างเดียว

นิยาม (แบบ ก):  ณ เวลาออกพยากรณ์ t (ปลายช่วง 5 นาทีล่าสุดของข้อมูลภายนอก)
    target = ค่าสถิติของ PM2.5 รายวินาทีในห้อง ในช่วง (t+55, t+60] นาที
    สถิติ 5 นาที: mean, P70, P75, P80, P95  -> คอลัมน์ y_mean, y_P70, y_P75, y_P80, y_P95
Features: ภายนอกเท่านั้น (ณ เวลา <= t) - out_pm25, out_temp, out_humid, ลม, ฝน, ความกดอากาศ, เวลา, ฤดู
ฤดูภาคใต้ (ตามเดือนของเวลา target) เรียงจากเดือนแรก: pre-monsoon พ.ค.-ก.ย. / monsoon ต.ค.-ม.ค. / summer ก.พ.-เม.ย.

การทำความสะอาด target
  - ค่ารายวินาที > 1000 = glitch ตัดทิ้ง
  - ช่วง 5 นาทีที่มีข้อมูล < 60 วินาที -> NaN
  - ค่า 5 นาที > 500 -> NaN
  - spike จากคน (exclusions.py: วันที่ระบุ 08:00-11:00) -> NaN
  - ช่วงสงสัยเซนเซอร์ตก 2026-02-26..2026-03-09 ไม่ตัดที่นี่ แต่ทำ flag `in_drop_period` ให้สคริปต์เทรนเลือก
ผลลัพธ์: data/supat_pm25_h1.pkl"""
import glob, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
sys.path.insert(0, HERE)
from exclusions import human_spike_mask

SRC = r"E:\merged_daily"
WEATHER = os.path.join(HERE, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
CACHE = os.path.join(OUT, "indoor_pm25_5min_mean_p70_p75_p80_p95.csv")
GLITCH, MAX5, MIN_SEC = 1000, 500, 60
HORIZON_STEPS = 12                     # 12 x 5 นาที = 60 นาที
DROP_PERIOD = ("2026-02-26", "2026-03-10")  # [start, end)
STATS = ["mean", "P70", "P75", "P80", "P95"]
DIR_DEG = {d: i * 22.5 for i, d in enumerate("N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}
# ฤดูภาคใต้ 3 ฤดู เรียงตามเดือนแรกของข้อมูล (พ.ค. 2025):
#   1 pre-monsoon = ฤดูฝน พ.ค.-ก.ย.   2 monsoon = ฤดูฝนตกหนัก ต.ค.-ม.ค.   3 summer = ฤดูร้อน ก.พ.-เม.ย.
# (ยืนยันด้วยฝนรายเดือนจากสถานีเอง: ฝนน้อยสุด ก.พ.-เม.ย., ฝนหนักสุด ต.ค.-ม.ค. - พ.ย. 507 มม.)
SEASON = {5: "pre-monsoon", 6: "pre-monsoon", 7: "pre-monsoon", 8: "pre-monsoon", 9: "pre-monsoon",
          10: "monsoon", 11: "monsoon", 12: "monsoon", 1: "monsoon",
          2: "summer", 3: "summer", 4: "summer"}
SEASON_ORDER = ["pre-monsoon", "monsoon", "summer"]

# ---------- indoor: รายวินาที -> สถิติ 5 นาที (ป้ายเวลา = ปลายช่วง) ----------
if not os.path.exists(CACHE):
    parts = []
    for f in sorted(glob.glob(os.path.join(SRC, "merge_PM_Original_*.csv"))):
        d = pd.read_csv(f, usecols=["datetime", "PM2_5"], encoding="utf-8-sig")
        d["datetime"] = pd.to_datetime(d["datetime"], format="%d-%m-%Y-%H-%M-%S")
        d = d[d["PM2_5"] <= GLITCH]
        g = d.groupby(d["datetime"].dt.floor("5min"))["PM2_5"]
        a = g.agg(["mean", "size"])
        q = g.quantile([0.7, 0.75, 0.8, 0.95]).unstack()
        q.columns = [f"P{int(round(c * 100))}" for c in q.columns]
        parts.append(a.join(q))
        print(os.path.basename(f), flush=True)
    s = pd.concat(parts)
    s = s.groupby(level=0).first()
    s.index = s.index + pd.Timedelta("5min")   # ต้นช่วง -> ปลายช่วง (ตรงกับข้อมูลภายนอก)
    s.index.name = "window_end"
    s.to_csv(CACHE, float_format="%.3f")
ind = pd.read_csv(CACHE, parse_dates=["window_end"], index_col="window_end")
ind = ind[ind["size"] >= MIN_SEC]
for k in STATS:
    ind.loc[ind[k] > MAX5, k] = np.nan
ind.loc[human_spike_mask(ind.index - pd.Timedelta("5min")).values, STATS] = np.nan

# ---------- outdoor (ป้ายเวลา = ปลายช่วง 5 นาที) ----------
w = pd.read_csv(WEATHER, usecols=["datetime", "out_pm25", "out_temp", "out_humid", "Wind_Speed", "Wind_Dir", "Rain", "Bar"])
w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M")
w = w[~w.index.duplicated()].sort_index()
deg = np.deg2rad(w["Wind_Dir"].map(DIR_DEG))
w["calm"] = deg.isna() & w["Wind_Speed"].notna()
w["wind_u"] = (w["Wind_Speed"] * np.sin(deg)).where(w["Wind_Speed"].notna()).fillna(0).where(w["Wind_Speed"].notna())
w["wind_v"] = (w["Wind_Speed"] * np.cos(deg)).where(w["Wind_Speed"].notna()).fillna(0).where(w["Wind_Speed"].notna())
w["calm"] = w["calm"].astype(float).where(w["Wind_Speed"].notna())
w = w.drop(columns="Wind_Dir")

grid = pd.date_range("2025-04-29", "2026-05-02", freq="5min")
w = w.reindex(grid)

H = 12  # จำนวนช่วงต่อชั่วโมง
def roll(x, hours, fn="mean"):
    return getattr(x.rolling(H * hours, min_periods=max(1, H * hours // 2)), fn)()

F = pd.DataFrame(index=grid)
for c in ["out_pm25", "out_temp", "out_humid"]:
    F[c] = w[c]
    for lag_min in [15, 30, 60, 120, 180, 360, 1440]:
        F[f"{c}_lag{lag_min}m"] = w[c].shift(lag_min // 5)
    for hh in [1, 3, 6, 24]:
        F[f"{c}_mean{hh}h"] = roll(w[c], hh)
    F[f"{c}_diff1h"] = w[c] - w[c].shift(H)
F["out_pm25_std1h"] = roll(w["out_pm25"], 1, "std")
F["out_pm25_max3h"] = roll(w["out_pm25"], 3, "max")
F["out_pm25_min24h"] = roll(w["out_pm25"], 24, "min")

DAVIS = []
for c in ["Wind_Speed", "wind_u", "wind_v"]:
    F[c] = w[c]; DAVIS.append(c)
    for hh in [1, 3, 6]:
        F[f"{c}_mean{hh}h"] = roll(w[c], hh); DAVIS.append(f"{c}_mean{hh}h")
F["calm_frac3h"] = roll(w["calm"], 3); DAVIS.append("calm_frac3h")
F["Rain"] = w["Rain"]; DAVIS.append("Rain")
for hh in [1, 3, 24]:
    F[f"Rain_sum{hh}h"] = w["Rain"].rolling(H * hh, min_periods=1).sum(); DAVIS.append(f"Rain_sum{hh}h")
rained = (w["Rain"] > 0)
last_rain = pd.Series(np.where(rained, np.arange(len(w)), np.nan), index=grid).ffill()
F["hours_since_rain"] = ((np.arange(len(w)) - last_rain) / H).clip(upper=72).fillna(72); DAVIS.append("hours_since_rain")
F["Bar"] = w["Bar"]; DAVIS.append("Bar")
F["Bar_diff3h"] = w["Bar"] - w["Bar"].shift(3 * H); DAVIS.append("Bar_diff3h")

# เวลา: ใช้ชั่วโมงของเวลา target (t+60) เพราะรู้ล่วงหน้าแน่นอน
tt = grid + pd.Timedelta(minutes=5 * HORIZON_STEPS)
hr = tt.hour + tt.minute / 60
F["hour_sin"], F["hour_cos"] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
F["dayofweek"] = tt.dayofweek
F["is_weekend"] = (tt.dayofweek >= 5).astype(int)
F["season"] = pd.Categorical(tt.month.map(SEASON), categories=SEASON_ORDER)
F["season_code"] = F["season"].cat.codes

# ---------- target: ค่าในห้องที่ t+60 ----------
indg = ind.reindex(grid)
for k in STATS:
    F[f"y_{k}"] = indg[k].shift(-HORIZON_STEPS)
F["target_time"] = tt
F["in_drop_period"] = (tt >= DROP_PERIOD[0]) & (tt < DROP_PERIOD[1])

# ข้อมูลภายนอก ณ t ต้องมี และ target อย่างน้อย 1 ตัวต้องมี
ycols = [f"y_{k}" for k in STATS]
D = F[F["out_pm25"].notna() & F[ycols].notna().any(axis=1)]
D = D[(D["target_time"] > "2025-05-01") & (D["target_time"] <= "2026-05-01")]
D.index.name = "issue_time"
OUTDOOR_CORE = [c for c in F.columns if c.startswith(("out_pm25", "out_temp", "out_humid"))]
TIME = ["hour_sin", "hour_cos", "dayofweek", "is_weekend", "season_code"]
meta = {"features_full": OUTDOOR_CORE + DAVIS + TIME, "features_no_davis": OUTDOOR_CORE + TIME,
        "davis": DAVIS, "targets": ycols, "horizon_min": 5 * HORIZON_STEPS}
D.to_pickle(os.path.join(OUT, "supat_pm25_h1.pkl"))
pd.Series(meta).to_json(os.path.join(OUT, "meta.json"), indent=2)

# ---------- สำเนาสำหรับเทรน ที่ไดร์ E ----------
EXPORT = r"E:\supat_train_dataset"
os.makedirs(EXPORT, exist_ok=True)
cols = ["target_time", "season", "in_drop_period"] + ycols + meta["features_full"]
D[cols].to_csv(os.path.join(EXPORT, "supat_pm25_1h_all.csv"), float_format="%.4f", date_format="%Y-%m-%d %H:%M")
for sname, g in D.groupby("season", observed=True):
    g[cols].to_csv(os.path.join(EXPORT, f"supat_pm25_1h_{SEASON_ORDER.index(sname) + 1}_{sname}.csv"), float_format="%.4f", date_format="%Y-%m-%d %H:%M")
pd.Series(meta).to_json(os.path.join(EXPORT, "meta.json"), indent=2)

print(f"rows={len(D):,}  {D.index.min()} -> {D.index.max()}  features full={len(meta['features_full'])} no_davis={len(meta['features_no_davis'])}")
summ = D.groupby("season", observed=True)[ycols].agg(["count", lambda s: (s > 55.5).sum()])
summ.columns = [f"{a}_{'n' if b == 'count' else 'gt55.5'}" for a, b in summ.columns]
print(summ.to_string())
print("rows in drop period:", int(D["in_drop_period"].sum()))
print("feature missing % (top):\n", (D[meta["features_full"]].isna().mean() * 100).sort_values(ascending=False).head(8).round(2).to_string())
