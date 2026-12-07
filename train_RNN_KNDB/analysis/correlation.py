r"""
วิเคราะห์ความสัมพันธ์ตามเวลา (ไม่เกี่ยวกับโมเดล ไม่ต้องเทรน)
  1) cross-correlation : ฝุ่นนอก (out_pm25_p95) ย้อนหลัง L นาที  เทียบกับ  ฝุ่นในห้อง (P95) ตอนนี้
       L > 0 = ฝุ่นนอกนำหน้า (ฝุ่นในห้องตามหลัง)   L < 0 = ฝุ่นในห้องนำหน้า
  2) autocorrelation  : ฝุ่นในห้อง/ฝุ่นนอก เทียบกับตัวเองย้อนหลัง (ดูความจำ, รอบรายวัน/รายสัปดาห์)
ใช้เฉพาะช่วง Development (ก่อน TEST_START) เพื่อไม่ให้ข้อมูล Test มีผลต่อการออกแบบโมเดล

  python analysis/correlation.py      -> analysis/*.png, analysis/correlation_summary.txt
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import RNN  # noqa: E402  (ใช้แค่ชื่อไฟล์และ TEST_START)

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1f9d6b"
plt.rcParams.update({
    "font.family": "Tahoma", "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.6,
})

STEP = 5                     # นาทีต่อ 1 แถว
CCF_MAX = 180                # cross-correlation: ดู ±3 ชม.
ACF_MAX = 8 * 24 * 60        # autocorrelation: ดูถึง 8 วัน


def load():
    x = pd.read_csv(RNN.INPUT_FILE, parse_dates=["datetime"], index_col="datetime")["out_pm25_p95"]
    y = pd.read_csv(RNN.TARGET_FILE, parse_dates=["datetime"], index_col="datetime")[RNN.TARGET]
    df = pd.DataFrame({"out": x, "in": y})
    return df[df.index < pd.Timestamp(RNN.TEST_START)]          # Development เท่านั้น


def remove_daily_cycle(s):
    """ลบค่าเฉลี่ยของแต่ละช่วง 5 นาทีของวัน (ตัดผลของรอบรายวันออก)"""
    slot = s.index.hour * 60 + s.index.minute
    return s - s.groupby(slot).transform("mean")


def ccf(out, ind, max_min):
    """corr(out[t - L], in[t]) สำหรับ L = -max..+max นาที"""
    lags = np.arange(-max_min, max_min + STEP, STEP)
    return pd.Series([ind.corr(out.shift(L // STEP)) for L in lags], index=lags)


def acf(s, max_min, every=STEP):
    lags = np.arange(0, max_min + every, every)
    return pd.Series([s.corr(s.shift(L // STEP)) for L in lags], index=lags)


def peak(c):
    return int(c.idxmax()), float(c.max())


def plot_ccf(curves):
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for (label, c), col in zip(curves.items(), [C1, C2, C3]):
        L, r = peak(c)
        ax.plot(c.index, c.values, color=col, label=f"{label}  (สูงสุดที่ {L:+d} นาที, r={r:.2f})")
        ax.plot([L], [r], "o", color=col, ms=6)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("L (นาที)   ← ฝุ่นในห้องนำหน้า  |  ฝุ่นนอกนำหน้า →")
    ax.set_ylabel("correlation")
    ax.set_title("Cross-correlation: ฝุ่นนอก ย้อนหลัง L นาที เทียบกับ ฝุ่นในห้อง ตอนนี้ (Development)")
    ax.legend(loc="lower center", fontsize=9)
    fig.tight_layout()
    return fig


def plot_acf(curves, max_hours, title):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for (label, c), col in zip(curves.items(), [C1, C2, C3]):
        ax.plot(c.index / 60, c.values, color=col, label=label)
    if max_hours > 30:
        for d in range(1, int(max_hours // 24) + 1):
            ax.axvline(24 * d, color=INK2, lw=0.6, ls=":")
        ax.set_xticks(np.arange(0, max_hours + 1, 24))
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("ย้อนหลัง (ชั่วโมง)")
    ax.set_ylabel("correlation")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def first_below(c, level):
    below = c[c < level]
    return int(below.index[0]) if len(below) else None


def main():
    df = load()
    out, ind = df["out"], df["in"]
    lines = [f"ข้อมูล Development {df.index[0]} .. {df.index[-1]}  ({len(df)} แถว)",
             f"มีค่าพร้อมกันทั้งคู่ {int((out.notna() & ind.notna()).sum())} แถว", ""]

    # ---------- 1) cross-correlation ----------
    curves = {
        "ค่าดิบ": ccf(out, ind, CCF_MAX),
        "ตัดรอบรายวันออก": ccf(remove_daily_cycle(out), remove_daily_cycle(ind), CCF_MAX),
        "การเปลี่ยนแปลงราย 30 นาที": ccf(out.diff(6), ind.diff(6), CCF_MAX),
    }
    lines.append("[Cross-correlation] ฝุ่นนอกย้อนหลัง L นาที vs ฝุ่นในห้องตอนนี้ (L>0 = ฝุ่นนอกนำหน้า)")
    for label, c in curves.items():
        L, r = peak(c)
        lines.append(f"  {label:<28s} สูงสุดที่ L={L:+4d} นาที  r={r:.3f}   (ที่ L=0: r={c.loc[0]:.3f}, "
                     f"L=+60: r={c.loc[60]:.3f})")
    pd.DataFrame(curves).rename_axis("lag_min").to_csv(os.path.join(HERE, "ccf.csv"), float_format="%.4f")
    save(plot_ccf(curves), "1_cross_correlation.png")

    # ---------- 2) autocorrelation ----------
    short = {"ฝุ่นในห้อง": acf(ind, 6 * 60), "ฝุ่นนอก": acf(out, 6 * 60)}
    long = {"ฝุ่นในห้อง": acf(ind, ACF_MAX, every=30), "ฝุ่นนอก": acf(out, ACF_MAX, every=30)}
    lines += ["", "[Autocorrelation] เทียบกับตัวเองย้อนหลัง"]
    for label in short:
        s, lg = short[label], long[label]
        lines.append(f"  {label}: r(5 นาที)={s.loc[5]:.3f}  r(30)={s.loc[30]:.3f}  r(60)={s.loc[60]:.3f}  "
                     f"r(3 ชม.)={s.loc[180]:.3f}  | ลดต่ำกว่า 0.5 ที่ {first_below(lg, 0.5)} นาที"
                     f"  | r(24 ชม.)={lg.loc[1440]:.3f}  r(7 วัน)={lg.loc[10080]:.3f}")
    pd.DataFrame(long).rename_axis("lag_min").to_csv(os.path.join(HERE, "acf.csv"), float_format="%.4f")
    save(plot_acf(short, 6, "Autocorrelation ระยะสั้น (0–6 ชม.): ฝุ่น 'จำ' ค่าเดิมได้นานแค่ไหน"),
         "2_autocorrelation_6h.png")
    save(plot_acf(long, ACF_MAX / 60, "Autocorrelation ระยะยาว (0–8 วัน): เส้นประ = ทุก 24 ชม."),
         "3_autocorrelation_8d.png")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "correlation_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")


def save(fig, name):
    path = os.path.join(HERE, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("บันทึก", path)


if __name__ == "__main__":
    main()
