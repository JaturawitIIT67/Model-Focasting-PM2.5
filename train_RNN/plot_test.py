r"""
วาดกราฟผล Test ของ RNN.py  ->  results_supat/<TARGET>/plots/*.png
  python plot_test.py                                       วาดทุกรูป
  python plot_test.py "2026-05-01 12:00" "2026-05-02 12:00"  ซูมเฉพาะช่วงที่กำหนด -> plots/zoom_*.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

import RNN

RES = RNN.OUT_DIR
PLOT_DIR = os.path.join(RES, "plots")

# สี (ค่าจริง = เทาเข้ม, RNN = น้ำเงิน, ค่าข้างหน้า=ค่าตอนนี้ = ส้ม)
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ACTUAL, RNN_C, PERSIST = "#52514e", "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": "Tahoma", "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 1.2,
})


def load_predictions():
    """ค่าจริงและค่าทำนาย (seed 0) เรียงตาม 'เวลาที่ถูกทำนาย' ของแต่ละ step"""
    df = pd.read_csv(os.path.join(RES, "test_predictions_seed0.csv"),
                     parse_dates=["datetime"], index_col="datetime")
    return df


def series_at(df, minutes):
    """ค่าจริง/ทำนาย ของ step +minutes วางที่เวลาเป้าหมาย"""
    s = df[[f"actual_t+{minutes}min", f"pred_t+{minutes}min"]].copy()
    s.columns = ["actual", "pred"]
    s.index = s.index + pd.Timedelta(minutes=minutes)
    return s.asfreq("5min")                      # ช่วงที่ขาดจะเป็นช่องว่างในกราฟ


def persistence_report():
    """ค่าข้างหน้า = ค่าตอนนี้ บนจุดทดสอบชุดเดียวกับโมเดล"""
    best = RNN.json.load(open(os.path.join(RES, "best_params.json"), encoding="utf-8"))
    data = RNN.load_data()
    t = RNN.usable_times(data, best["params"]["seq_len"])
    _, test_t = RNN.dev_test_split(data, t)
    now = data["Y"][test_t - 1, 0]                 # ฝุ่นภายในห้อง ณ เวลา t (Y[t-1, 0] = y[t])
    P = np.repeat(now[:, None], RNN.HORIZON, axis=1)
    Y = data["Y"][test_t].copy()
    Y[np.isnan(now)] = np.nan                      # ไม่มีค่า ณ เวลา t -> ไม่นับจุดนั้น
    return RNN.report_by_step(Y, P).iloc[:RNN.HORIZON]


def rnn_report():
    """ค่าเฉลี่ย 3 seed จาก test_summary.csv"""
    s = pd.read_csv(os.path.join(RES, "test_summary.csv"), header=[0, 1], index_col=0)
    s = s.xs("mean", axis=1, level=1)
    s = s[s.index != "all"]
    return s.astype(float)


def plot_month(df):
    """ทั้งเดือน: ค่าจริงเทียบค่าทำนาย +60 นาที"""
    s = series_at(df, 60)
    fig, ax = plt.subplots(figsize=(13, 4.2))
    ax.plot(s.index, s["actual"], color=ACTUAL, lw=0.9, label="ค่าจริง")
    ax.plot(s.index, s["pred"], color=RNN_C, lw=0.9, label="RNN ทำนายล่วงหน้า 60 นาที")
    ax.axhline(RNN.EXTREME, color=INK2, lw=0.8, ls="--")
    ax.text(s.index[0], RNN.EXTREME + 3, f"เกณฑ์ extreme {RNN.EXTREME}", color=INK2, fontsize=9)
    ax.set_title(f"Test พ.ค. 2026: PM2.5 {RNN.TARGET} ค่าจริงเทียบค่าทำนายล่วงหน้า 60 นาที")
    ax.set_ylabel("µg/m³")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend(loc="upper right", ncol=2)
    return fig


def plot_zoom(df, start, end=None):
    """ซูมช่วง start..end (ไม่ใส่ end = 1 วัน): +5, +30, +60 นาที"""
    start = pd.Timestamp(start)
    end = start + pd.Timedelta("1D") if end is None else pd.Timestamp(end)
    one_day = end - start == pd.Timedelta("1D") and start == start.normalize()
    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, sharey=True)
    for ax, m in zip(axes, [5, 30, 60]):
        s = series_at(df, m).loc[start:end]
        ax.plot(s.index, s["actual"], color=ACTUAL, label="ค่าจริง")
        ax.plot(s.index, s["pred"], color=RNN_C, label="RNN")
        ax.axhline(RNN.EXTREME, color=INK2, lw=0.8, ls="--")
        ax.set_title(f"ล่วงหน้า {m} นาที", fontsize=10)
        ax.set_ylabel("µg/m³")
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M" if one_day else "%d/%m %H:%M"))
    axes[-1].set_xlim(start, end)
    title = f"ซูมวันที่ {start:%d/%m/%Y}" if one_day else f"ซูม {start:%d/%m/%Y %H:%M} – {end:%d/%m/%Y %H:%M}"
    fig.suptitle(title,
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_metrics(rnn, base):
    """RMSE / MAE ราย step: RNN เทียบ ค่าข้างหน้า = ค่าตอนนี้ (รวม / ปกติ / extreme)"""
    minutes = np.arange(1, RNN.HORIZON + 1) * 5
    panels = [("RMSE", "ทุกช่วง: RMSE"), ("MAE", "ทุกช่วง: MAE"),
              ("normal_RMSE", "ช่วงปกติ (≤ 55.5): RMSE"),
              ("tail_RMSE", "ช่วง extreme (> 55.5): tail-RMSE")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (col, title) in zip(axes.flat, panels):
        ax.plot(minutes, rnn[col].values, color=RNN_C, marker="o", ms=4, lw=2, label="RNN")
        ax.plot(minutes, base[col].values, color=PERSIST, marker="o", ms=4, lw=2,
                label="ค่าข้างหน้า = ค่าตอนนี้")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(minutes)
        ax.set_xlabel("ทำนายล่วงหน้า (นาที)")
        ax.set_ylabel("µg/m³")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("ความคลาดเคลื่อนบน Test ราย step (RNN = เฉลี่ย 3 seed)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return fig


def plot_scatter(df):
    """ค่าจริงเทียบค่าทำนาย ที่ +5 และ +60 นาที"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
    for ax, m in zip(axes, [5, 60]):
        s = series_at(df, m).dropna()
        hb = ax.hexbin(s["actual"], s["pred"], gridsize=60, bins="log", cmap="Blues", mincnt=1)
        lim = max(s["actual"].max(), s["pred"].max()) * 1.02
        ax.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls="--")
        ax.axvline(RNN.EXTREME, color=INK2, lw=0.6, ls=":")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_title(f"ล่วงหน้า {m} นาที", fontsize=10)
        ax.set_xlabel("ค่าจริง (µg/m³)")
        ax.grid(False)
    axes[0].set_ylabel("ค่าทำนาย (µg/m³)")
    fig.colorbar(hb, ax=axes, label="จำนวนจุด (log)")
    fig.suptitle("ค่าจริงเทียบค่าทำนาย (เส้นประ = ทำนายตรง, จุดใต้เส้น = ทำนายต่ำกว่าจริง)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    return fig


def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("บันทึก", path)


def main():
    os.makedirs(os.path.join(PLOT_DIR, "2_daily"), exist_ok=True)
    df = load_predictions()
    if len(sys.argv) == 3:                                     # ซูมช่วงที่กำหนดเองอย่างเดียว
        start, end = pd.Timestamp(sys.argv[1]), pd.Timestamp(sys.argv[2])
        save(plot_zoom(df, start, end), f"zoom_{start:%Y%m%d_%H%M}_{end:%Y%m%d_%H%M}.png")
        return
    save(plot_month(df), "1_test_month_60min.png")
    for day in df.index.normalize().unique():                 # ซูมรายวัน เฉพาะวันที่มีค่าทำนาย
        save(plot_zoom(df, day), os.path.join("2_daily", f"{day:%Y-%m-%d}.png"))
    save(plot_metrics(rnn_report(), persistence_report()), "3_error_by_step.png")
    save(plot_scatter(df), "4_scatter_actual_vs_pred.png")


if __name__ == "__main__":
    main()
