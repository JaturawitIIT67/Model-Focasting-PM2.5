r"""
จัดการยอดสั้น (น่าจะเกิดจากเซนเซอร์) ในฝุ่นห้อง KNDB ด้วย time interpolate แล้ววาดกราฟรายปีแยกรายเดือน

  python KNDB_Interpolate/interpolate_kndb.py

อ่าน : model_supat/data/indoor_kndb_pm25_5min_p95.csv   (ไม่แก้ไฟล์นี้)
เขียน: KNDB_Interpolate/indoor_kndb_pm25_5min_p95_interp.csv   (คอลัมน์ datetime,P95 เหมือนเดิม)
       KNDB_Interpolate/spikes_removed.csv                      (จุดที่ถูกแทนค่า: ค่าเดิม -> ค่าใหม่)
       KNDB_Interpolate/kndb_year_by_month.png                  (13 แถว แถวละ 1 เดือน)

ยอดสั้น = P95 สูงกว่าค่ามัธยฐาน ±30 นาทีรอบข้าง > 1.8 เท่า และสูงกว่า > 20 µg/m³ และยาว <= 3 จุด (15 นาที)
  -> ตั้งเป็นค่าว่าง แล้วเติมด้วย time interpolate จากค่าก่อน/หลัง
ไม่แตะ: ช่องว่างเดิม (เซนเซอร์ไม่มีข้อมูล) ยังเป็นค่าว่าง, ช่วงฝุ่นสูงยาว, วันที่ 6 ธ.ค. 2025
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "data", "indoor_kndb_pm25_5min_p95.csv")
OUT_CSV = os.path.join(HERE, "indoor_kndb_pm25_5min_p95_interp.csv")
RATIO, DIFF, MAX_LEN = 1.8, 20, 3              # รอบแรกใช้ 3, 30 แล้วยอดเช้าหลายจุดหลุด จึงลดลง
Y_MAX = 150                                   # แกน y ของกราฟ (ยอดที่สูงกว่านี้ทะลุขอบ)

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C_RAW, C_NEW, C_SPIKE = "#b9b8b3", "#2a78d6", "#eb6834"
plt.rcParams.update({
    "font.family": "Tahoma", "font.size": 9,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
})
TH_MONTH = ["", "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]


def find_short_spikes(y):
    base = y.rolling(13, center=True, min_periods=6).median()
    hit = ((y > RATIO * base) & (y - base > DIFF)).fillna(False)
    run = (hit != hit.shift()).cumsum()
    run_len = hit.groupby(run).transform("sum")
    return hit & (run_len <= MAX_LEN)


def interpolate_spikes(y, spike):
    filled = y.mask(spike).interpolate(method="time")
    out = y.copy()
    out[spike] = filled[spike]                # แทนเฉพาะจุดยอดสั้น ช่องว่างเดิมไม่เติม
    return out


def plot_year(y, new, spike, path):
    months = pd.period_range(y.index[0].to_period("M"), y.index[-1].to_period("M"), freq="M")
    months = [m for m in months if y[str(m)].notna().sum() > 288]      # ข้าม "เดือน" ที่มีข้อมูลไม่ถึง 1 วัน
    fig, axes = plt.subplots(len(months), 1, figsize=(18, 2.1 * len(months)))
    for ax, m in zip(axes, months):
        s, e = m.start_time, m.end_time
        r, n, sp = y[s:e], new[s:e], spike[s:e]
        ax.plot(r.index, r.values, color=C_RAW, lw=0.8, label="ข้อมูลเดิม")
        ax.plot(n.index, n.values, color=C_NEW, lw=0.9, label="หลัง interpolate")
        pts = r[sp]
        ax.scatter(pts.index, pts.clip(upper=Y_MAX - 3).values, s=22, color=C_SPIKE, zorder=3,
                   edgecolors=SURFACE, linewidths=1, label="ยอดสั้นที่ถูกแทนค่า")
        for t, v in pts[pts > Y_MAX].items():
            ax.annotate(f"{v:.0f}", (t, Y_MAX - 3), xytext=(4, -2), textcoords="offset points",
                        fontsize=8, color=INK2)
        ax.set_xlim(s, e)
        ax.set_ylim(0, Y_MAX)
        ax.set_title(f"{TH_MONTH[m.month]} {m.year + 543 - 2500}   (แทนค่า {int(sp.sum())} จุด)")
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=range(1, 32, 2)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d"))
        ax.set_ylabel("µg/m³")
    axes[0].legend(loc="upper right", ncol=3)
    fig.suptitle(f"ฝุ่น PM2.5 (P95) ห้อง KNDB ราย 5 นาที : ก่อน/หลังแทนยอดสั้นด้วย time interpolate "
                 f"(แกน y ตัดที่ {Y_MAX} ; ตัวเลข = ค่าเดิมที่เกินขอบ)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    y = pd.read_csv(SRC, parse_dates=["datetime"], index_col="datetime")["P95"]
    spike = find_short_spikes(y)
    new = interpolate_spikes(y, spike)

    new.to_frame("P95").to_csv(OUT_CSV, float_format="%.3f")
    pd.DataFrame({"P95_original": y[spike], "P95_interpolated": new[spike]}).to_csv(
        os.path.join(HERE, "spikes_removed.csv"), float_format="%.3f")
    plot_year(y, new, spike, os.path.join(HERE, "kndb_year_by_month.png"))

    print(f"แทนค่า {int(spike.sum())} จุด  (ค่าว่างเดิม {int(y.isna().sum())} -> หลังแทน {int(new.isna().sum())})")
    print(f"สูงสุด: เดิม {y.max():.1f} -> ใหม่ {new.max():.1f} ; แถวที่ > 55.5: {int((y > 55.5).sum())} -> {int((new > 55.5).sum())}")
    print("บันทึก", OUT_CSV)


if __name__ == "__main__":
    main()
