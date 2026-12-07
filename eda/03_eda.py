r"""การวิเคราะห์ข้อมูลเบื้องต้น (EDA) และความสัมพันธ์ระหว่างตัวแปร: ภายนอก -> ห้อง supat
ข้อมูลราย 5 นาที ช่วง 1 พ.ค. 2025 - 30 เม.ย. 2026  ผลลัพธ์อยู่ในโฟลเดอร์ eda/outputs/"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # โฟลเดอร์ model_supat
WEATHER = os.path.join(HERE, "..", "meteorology", "WEATHER_AND_PM_FINAL_2025_2026 (1).csv")
INDOOR = os.path.join(HERE, "data", "indoor_supat_5min.csv")
OUT = os.path.join(HERE, "eda", "outputs")
os.makedirs(OUT, exist_ok=True)

# ---------- style (reference palette จาก dataviz skill) ----------
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.6, "font.size": 10, "legend.frameon": False,
})
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", BLUE, "#f0efec", "#e34948", "#a32d2d"])
C_IN, C_OUT = ORANGE, BLUE  # ในห้อง = ส้ม, ภายนอก = น้ำเงิน ใช้ตรงกันทุกกราฟ
DIR16 = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()

def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=130); plt.close(fig)

# ---------- load ----------
w = pd.read_csv(WEATHER, usecols=["datetime", "out_pm25", "out_temp", "out_humid",
                                  "Wind_Speed", "Wind_Dir", "Rain", "Bar"])
w.index = pd.to_datetime(w.pop("datetime"), format="%d/%m/%Y %H:%M")
w = w[~w.index.duplicated()].sort_index().asfreq("5min")
deg = np.deg2rad(w["Wind_Dir"].map({d: i * 22.5 for i, d in enumerate(DIR16)}))
w["wind_u"] = (w["Wind_Speed"] * np.sin(deg)).fillna(0)
w["wind_v"] = (w["Wind_Speed"] * np.cos(deg)).fillna(0)

ind = pd.read_csv(INDOOR, parse_dates=["datetime"], index_col="datetime")
raw_ind = ind.copy()
ind = ind[ind["n_sec"] >= 60].copy()
n_spike = int((ind["in_pm25"] > 500).sum())
ind.loc[ind["in_pm25"] > 500, "in_pm25"] = np.nan

grid = pd.date_range("2025-05-01 00:05", "2026-05-01 00:00", freq="5min")
w = w.reindex(grid)
ind = ind.reindex(grid)
df = w.join(ind[["in_pm25", "in_temp", "in_hum"]])
both = df.dropna(subset=["in_pm25", "out_pm25"])

OUTV = ["out_pm25", "out_temp", "out_humid", "Wind_Speed", "wind_u", "wind_v", "Rain", "Bar"]
INV = ["in_pm25", "in_temp", "in_hum"]
NICE = {"out_pm25": "PM2.5 out", "out_temp": "Temp out", "out_humid": "Hum out",
        "Wind_Speed": "Wind speed", "wind_u": "Wind u (E-W)", "wind_v": "Wind v (N-S)",
        "Rain": "Rain", "Bar": "Pressure", "in_pm25": "PM2.5 in", "in_temp": "Temp in", "in_hum": "Hum in"}

# ---------- 1. ความครบถ้วน + สถิติพรรณนา ----------
miss = pd.DataFrame({"n_valid": df[OUTV + INV].notna().sum(),
                     "pct_valid": df[OUTV + INV].notna().mean() * 100,
                     "Wind_Dir_calm_pct": np.nan})
miss.loc["Wind_Speed", "Wind_Dir_calm_pct"] = (df["Wind_Dir"].isna() & df["Wind_Speed"].notna()).mean() * 100
miss.to_csv(os.path.join(OUT, "01_completeness.csv"), float_format="%.2f")
desc = df[OUTV + INV].describe(percentiles=[.05, .25, .5, .75, .95]).T
desc["skew"] = df[OUTV + INV].skew()
desc.to_csv(os.path.join(OUT, "02_descriptive_stats.csv"), float_format="%.3f")
cov_month = df[["in_pm25", "out_pm25"]].notna().all(axis=1).resample("MS").mean() * 100
cov_month.to_csv(os.path.join(OUT, "03_monthly_coverage_pct.csv"), header=["pct_rows_with_in_and_out"], float_format="%.1f")
print("rows on grid", len(df), "| rows with both PM", len(both), "| spikes removed", n_spike,
      "| windows <60s dropped", int((raw_ind["n_sec"] < 60).sum()))
print(desc.round(2).to_string())

# ---------- 2. correlation matrix ----------
hourly = df[OUTV + INV].resample("1h").mean()
corr_p = df[OUTV + INV].corr("pearson")
corr_s = df[OUTV + INV].corr("spearman")
corr_s_h = hourly.corr("spearman")
corr_p.to_csv(os.path.join(OUT, "04_corr_pearson_5min.csv"), float_format="%.3f")
corr_s.to_csv(os.path.join(OUT, "05_corr_spearman_5min.csv"), float_format="%.3f")
corr_s_h.to_csv(os.path.join(OUT, "06_corr_spearman_hourly.csv"), float_format="%.3f")
print("\nSpearman (5-min): outdoor vs indoor\n", corr_s.loc[OUTV, INV].round(3))
print("\nPearson (5-min): outdoor vs indoor\n", corr_p.loc[OUTV, INV].round(3))

fig, ax = plt.subplots(figsize=(8.5, 7))
lab = [NICE[c] for c in OUTV + INV]
im = ax.imshow(corr_s.values, cmap=DIV, vmin=-1, vmax=1)
ax.set_xticks(range(len(lab)), lab, rotation=45, ha="right"); ax.set_yticks(range(len(lab)), lab)
ax.grid(False)
for i in range(len(lab)):
    for j in range(len(lab)):
        v = corr_s.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > .6 else INK)
ax.axhline(len(OUTV) - .5, color=INK, lw=1); ax.axvline(len(OUTV) - .5, color=INK, lw=1)
fig.colorbar(im, ax=ax, shrink=.8, label="Spearman ρ")
ax.set_title("Spearman correlation (5-min data)", loc="left")
save(fig, "fig01_corr_heatmap.png")

# ---------- 3. time series รายวัน: ใน vs นอก ----------
daily = df.resample("D").mean(numeric_only=True)
fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for ax, (i, o, u) in zip(axes, [("in_pm25", "out_pm25", "PM2.5 (µg/m³)"),
                                ("in_temp", "out_temp", "Temperature (°C)"),
                                ("in_hum", "out_humid", "Relative humidity (%)")]):
    ax.plot(daily.index, daily[o], color=C_OUT, label="Outdoor")
    ax.plot(daily.index, daily[i], color=C_IN, label="Indoor (supat)")
    ax.set_ylabel(u); ax.legend(loc="upper left", ncol=2)
axes[0].axvspan(pd.Timestamp("2026-02-26"), pd.Timestamp("2026-03-10"), color=YELLOW, alpha=.15, lw=0)
axes[0].text(pd.Timestamp("2026-02-27"), axes[0].get_ylim()[1] * .9, "suspected\nsensor drop", fontsize=8, color=INK2)
axes[0].set_title("Daily mean: indoor vs outdoor", loc="left")
save(fig, "fig02_daily_timeseries.png")

# ---------- 4. scatter ใน vs นอก (hexbin) ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
for ax, (i, o, u) in zip(axes, [("in_pm25", "out_pm25", "PM2.5 (µg/m³)"),
                                ("in_temp", "out_temp", "Temperature (°C)"),
                                ("in_hum", "out_humid", "RH (%)")]):
    d = df[[i, o]].dropna()
    hi = d.quantile(.995).max(); lo = d.quantile(.002).min()
    d = d[(d[i] <= hi) & (d[o] <= hi)]
    ax.hexbin(d[o], d[i], gridsize=60, bins="log", cmap="Blues", mincnt=1)
    ax.plot([lo, hi], [lo, hi], "--", color=INK2, lw=1, label="y = x")
    b = np.polyfit(d[o], d[i], 1)
    xs = np.linspace(lo, hi, 50); ax.plot(xs, np.polyval(b, xs), color=ORANGE, lw=2, label=f"fit: y={b[0]:.2f}x{b[1]:+.1f}")
    ax.set_xlabel(f"Outdoor {u}"); ax.set_ylabel(f"Indoor {u}")
    ax.set_title(f"Spearman ρ = {d.corr('spearman').iloc[0, 1]:.2f}", loc="left"); ax.legend(loc="upper left")
    print(f"linear fit {i} = {b[0]:.3f} * {o} + {b[1]:.2f}")
save(fig, "fig03_scatter_in_vs_out.png")

# ---------- 5. cross-correlation: ภายในตามหลังภายนอกกี่ชั่วโมง ----------
lags = np.arange(0, 12 * 12 + 1, 3)  # 0-12 ชม. ทุก 15 นาที
xc = pd.DataFrame(index=lags / 12)
for i, o in [("in_pm25", "out_pm25"), ("in_temp", "out_temp"), ("in_hum", "out_humid")]:
    # ใช้ความต่างจากค่าเฉลี่ยรายวัน (ตัดแนวโน้มฤดูกาล) เพื่อดูการตอบสนองระยะสั้น
    a = df[i] - df[i].rolling("1D", min_periods=60).mean()
    b = df[o] - df[o].rolling("1D", min_periods=60).mean()
    xc[NICE[i]] = [a.corr(b.shift(k), method="spearman") for k in lags]
xc.index.name = "lag_hours (outdoor leads)"
xc.to_csv(os.path.join(OUT, "07_cross_correlation_lag.csv"), float_format="%.3f")
print("\nbest lag (h):", xc.idxmax().to_dict(), "\nmax corr:", xc.max().round(3).to_dict())
fig, ax = plt.subplots(figsize=(9, 4.5))
for c, col in zip(xc.columns, [ORANGE, BLUE, AQUA]):
    ax.plot(xc.index, xc[c], color=col, label=c)
    k = xc[c].idxmax(); ax.plot(k, xc[c].max(), "o", color=col, ms=8, mec=SURF, mew=2)
    ax.annotate(f"{k:.2f} h", (k, xc[c].max()), xytext=(6, 6), textcoords="offset points", fontsize=9, color=INK2)
ax.set_xlabel("Lag: outdoor leads indoor by (hours)"); ax.set_ylabel("Spearman ρ (de-trended)")
ax.set_title("Lagged correlation, indoor(t) vs outdoor(t − lag)", loc="left"); ax.legend()
save(fig, "fig04_cross_correlation_lag.png")

# ---------- 6. รูปแบบรายชั่วโมงของวัน ----------
hr = df.groupby(df.index.hour)[["in_pm25", "out_pm25", "in_temp", "out_temp", "in_hum", "out_humid"]].mean()
hr.to_csv(os.path.join(OUT, "08_diurnal_mean_by_hour.csv"), float_format="%.2f")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (i, o, u) in zip(axes, [("in_pm25", "out_pm25", "PM2.5 (µg/m³)"),
                                ("in_temp", "out_temp", "Temperature (°C)"),
                                ("in_hum", "out_humid", "RH (%)")]):
    ax.plot(hr.index, hr[o], color=C_OUT, label="Outdoor", marker="o", ms=4)
    ax.plot(hr.index, hr[i], color=C_IN, label="Indoor", marker="o", ms=4)
    ax.set_xticks(range(0, 24, 3)); ax.set_xlabel("Hour of day"); ax.set_ylabel(u); ax.legend()
axes[0].set_title("Mean diurnal profile", loc="left")
save(fig, "fig05_diurnal_profile.png")

# ---------- 7. รายเดือน: I/O ratio + ความสัมพันธ์รายเดือน ----------
b2 = both[both["out_pm25"] > 5].copy()
b2["io_ratio"] = b2["in_pm25"] / b2["out_pm25"]
mon = b2.groupby(b2.index.to_period("M")).agg(
    in_pm25_median=("in_pm25", "median"), out_pm25_median=("out_pm25", "median"),
    io_ratio_median=("io_ratio", "median"))
mon["spearman_in_out"] = both.groupby(both.index.to_period("M")).apply(lambda g: g["in_pm25"].corr(g["out_pm25"], method="spearman"))
mon["in_temp_mean"] = df["in_temp"].resample("MS").mean().values[:len(mon)]
mon["out_temp_mean"] = df["out_temp"].resample("MS").mean().values[:len(mon)]
mon["rain_total_mm"] = df["Rain"].resample("MS").sum().values[:len(mon)]
mon.to_csv(os.path.join(OUT, "09_monthly_summary.csv"), float_format="%.3f")
print("\n", mon.round(2).to_string())
fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
x = mon.index.strftime("%b %y")
axes[0].bar(x, mon["io_ratio_median"], color=BLUE, width=.6)
axes[0].axhline(1, color=INK2, ls="--", lw=1)
axes[0].set_ylabel("Median indoor / outdoor"); axes[0].set_title("PM2.5 I/O ratio by month (outdoor > 5 µg/m³)", loc="left")
for xi, v in zip(x, mon["io_ratio_median"]): axes[0].text(xi, v + .02, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
axes[1].bar(x, mon["spearman_in_out"], color=AQUA, width=.6)
axes[1].set_ylabel("Spearman ρ (in vs out)"); axes[1].set_ylim(0, 1)
axes[1].set_title("Monthly correlation of indoor vs outdoor PM2.5", loc="left")
for xi, v in zip(x, mon["spearman_in_out"]): axes[1].text(xi, v + .02, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
save(fig, "fig06_monthly_io_ratio.png")

# ---------- 8. ทิศลม / ฝน / ความเร็วลม กับ PM2.5 ----------
wd = both.copy(); wd["Wind_Dir"] = df.loc[wd.index, "Wind_Dir"].fillna("Calm")
wd["io_ratio"] = wd["in_pm25"] / wd["out_pm25"].where(wd["out_pm25"] > 5)
g = wd.groupby("Wind_Dir").agg(n=("in_pm25", "size"), in_pm25_median=("in_pm25", "median"),
                               out_pm25_median=("out_pm25", "median"), io_ratio_median=("io_ratio", "median"))
g = g.reindex(["Calm"] + DIR16)
g.to_csv(os.path.join(OUT, "10_by_wind_direction.csv"), float_format="%.2f")
wd["rain_state"] = np.where(df.loc[wd.index, "Rain"].rolling(1).sum() > 0, "Raining",
                            np.where(df["Rain"].rolling(36, min_periods=1).sum().loc[wd.index] > 0, "≤3 h after rain", "No rain"))
rs = wd.groupby("rain_state").agg(n=("in_pm25", "size"), in_pm25_median=("in_pm25", "median"),
                                  out_pm25_median=("out_pm25", "median"), io_ratio_median=("io_ratio", "median"))
rs.to_csv(os.path.join(OUT, "11_by_rain_state.csv"), float_format="%.2f")
wd["ws_bin"] = pd.cut(df.loc[wd.index, "Wind_Speed"], [-.1, 0, 1, 2, 4, 8, 30], labels=["0", "0-1", "1-2", "2-4", "4-8", ">8"])
ws = wd.groupby("ws_bin", observed=True).agg(n=("in_pm25", "size"), in_pm25_median=("in_pm25", "median"),
                                             out_pm25_median=("out_pm25", "median"), io_ratio_median=("io_ratio", "median"))
ws.to_csv(os.path.join(OUT, "12_by_wind_speed.csv"), float_format="%.2f")
print("\n", g.round(2).to_string(), "\n\n", rs.round(2).to_string(), "\n\n", ws.round(2).to_string())

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), gridspec_kw={"width_ratios": [2.4, 1, 1.3]})
xx = np.arange(len(g)); bw = .38
for ax, tab, labels in [(axes[0], g, g.index), (axes[1], rs, rs.index), (axes[2], ws, ws.index.astype(str))]:
    xx = np.arange(len(tab))
    ax.bar(xx - bw / 2, tab["out_pm25_median"], bw, color=C_OUT, label="Outdoor")
    ax.bar(xx + bw / 2, tab["in_pm25_median"], bw, color=C_IN, label="Indoor")
    ax.set_xticks(xx, labels, rotation=45 if len(tab) > 6 else 0); ax.legend()
axes[0].set_ylabel("Median PM2.5 (µg/m³)")
axes[0].set_title("By wind direction", loc="left"); axes[1].set_title("By rain state", loc="left")
axes[2].set_title("By wind speed (km/h)", loc="left")
save(fig, "fig07_wind_rain_effect.png")

# ---------- 9. ตัวแปรภายนอกกับ PM2.5 ในห้อง: partial view หลังคุม PM2.5 ภายนอก ----------
# ส่วนที่เหลือของ in_pm25 หลังหักผลของ out_pm25 (log-linear) แล้วดูว่าตัวแปรอื่นยังสัมพันธ์อยู่ไหม
d = both[["in_pm25", "out_pm25"] + OUTV[1:]].dropna()
lb = np.polyfit(np.log1p(d["out_pm25"]), np.log1p(d["in_pm25"]), 1)
d["resid"] = np.log1p(d["in_pm25"]) - np.polyval(lb, np.log1p(d["out_pm25"]))
pr = d[OUTV[1:]].corrwith(d["resid"], method="spearman").rename("spearman_with_in_pm25_residual")
pr.to_csv(os.path.join(OUT, "13_partial_corr_after_out_pm25.csv"), float_format="%.3f")
print("\nresidual corr (after out_pm25):\n", pr.round(3))
