r"""
Multi-step LSTM ทำนาย PM2.5 ภายในห้อง KNDB ล่วงหน้า 1 ชั่วโมง จากข้อมูลภายนอก
  (คัดลอกจาก train_LSTM/LSTM.py ต่างกันแค่ไฟล์ target = ห้อง KNDB ; เทียบกับ train_RNN_KNDB ต่างกันแค่ nn.RNN -> nn.LSTM
   ข้อมูล การแบ่งข้อมูล ช่วงค้นหา seed และการวัดผลเหมือนกันทุกอย่าง เพื่อเทียบ RNN กับ LSTM ได้ยุติธรรม)
  - Input  (ภายนอก): data/final_data.csv  ฝุ่น P95/อุณหภูมิ/ความชื้นภายนอก (merged_daily)
                                         + ความกดอากาศ/ลม/ฝน (meteorology)
  - Target (ภายใน) : data/indoor_kndb_pm25_5min_p95.csv  ฝุ่น P95 ห้อง KNDB (cleaned/ห้องKNDB)
  - ข้อมูลทุก 5 นาที -> ทำนาย 12 ค่าพร้อมกัน (t+5, t+10, ..., t+60 นาที)
  - แบ่งข้อมูล
        Development : 2025-05-01 .. 2026-04-30  -> ใช้จูน hyperparameter และเทรนโมเดลสุดท้าย
        Test (unseen): 2026-05-01 .. 2026-05-31 -> ใช้วัดผลครั้งเดียวตอนท้าย
  - จูนด้วย random search + TimeSeriesSplit 5 fold บนช่วง Development
    เลือกชุดที่ RMSE (ค่าราย 5 นาที รวมทุก step) บน validation ต่ำสุด
  - ได้ best แล้ว เทรนใหม่กับ Development ทั้งหมด แล้วทดสอบกับ Test
  - วัดผล 2 กรณี: ช่วงปกติ (<= 55.5) และช่วง extreme (> 55.5: tail-RMSE, tail-MAE)
  - ถ้าคอมดับ ให้รันคำสั่งเดิมอีกครั้ง โปรแกรมจะทำต่อจากจุดที่ค้างไว้เอง

วิธีใช้:
  python LSTM.py search     # random search บน Development
  python LSTM.py test       # เทรนด้วย Development ทั้งหมด แล้ววัดผลบน Test
  python LSTM.py            # ทำทั้งสองขั้นต่อกัน
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import TimeSeriesSplit

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # ใช้ GPU ถ้ามี
EVAL_BATCH = 1024           # ขนาด batch ตอนประเมิน/ทำนาย (เล็กพอสำหรับ GPU 4 GB)


# =====================================================================
# 1) ตั้งค่า
# =====================================================================
INPUT_FILE = os.path.join(HERE, "data", "final_data.csv")
TARGET_FILE = os.path.join(HERE, "data", "indoor_kndb_pm25_5min_p95.csv")
TARGET = "P95"                                   # คอลัมน์ target (ข้อมูลมีแค่ P95)
OUT_PM = "out_pm25_p95"                          # ฝุ่นภายนอกใน final_data (สถิติเดียวกับ target)
OUT_DIR = os.path.join(HERE, "results_kndb", TARGET)

DATA_START = "2025-05-01"   # วันแรกของข้อมูล (ใช้แสดงใน log)
TEST_START = "2026-05-01"   # ตั้งแต่วันนี้เป็นต้นไป = Test (unseen) = พ.ค. 2026
MAX_FILL_STEPS = 6          # เติมค่าว่างใน input ด้วยค่าล่าสุด เฉพาะช่องว่างยาวรวม <= 6 step (30 นาที)

HORIZON = 12                # 12 step x 5 นาที = 1 ชั่วโมง
EXTREME = 55.5              # เกณฑ์ช่วง extreme (ug/m3)

N_TRIALS = 50               # จำนวนชุด hyperparameter ที่สุ่ม
N_FOLDS = 5                 # TimeSeriesSplit
EARLY_STOP_FRACTION = 0.1   # ส่วนท้ายของ train ในแต่ละ fold ที่กันไว้ทำ early stopping
MAX_EPOCHS = 100
PATIENCE = 10               # early stopping: หยุดเมื่อ loss ไม่ดีขึ้นกี่ epoch ติดกัน
TEST_SEEDS = 3              # ตอนทดสอบ เทรนโมเดลสุดท้ายซ้ำกี่ seed (ดูความนิ่งของผล)
SEED = 42

# ช่วงค้นหา: สุ่มเลือก 1 ค่าจากแต่ละรายการ (seq_len นับเป็น step 5 นาที: 12 = 1 ชม., 288 = 24 ชม.)
PARAM_SPACE = {
    "seq_len":       [12, 24, 36, 48, 72, 96, 144, 288],
    "hidden_size":   [16, 32, 64, 128, 256],
    "num_layers":    [1, 2, 3, 4, 5],
    "learning_rate": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "batch_size":    [32, 64, 128, 256, 512, 1024],
    "weight_decay":  [0.0, 1e-4, 1e-3],
}

# ช่องว่างระหว่าง train กับ validation (จำนวนตัวอย่าง) ต้องยาวกว่า window + horizon จึงไม่มีข้อมูลรั่ว
GAP = max(PARAM_SPACE["seq_len"]) + HORIZON

WIND_DIR_DEG = {d: i * 22.5 for i, d in enumerate(
    "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split())}
SEASON_OF_MONTH = {5: 0, 6: 0, 7: 0, 8: 0, 9: 0,         # ฤดูฝน
                   10: 1, 11: 1, 12: 1, 1: 1,            # ฤดูหนาว
                   2: 2, 3: 2, 4: 2}                     # ฤดูร้อน


def log(msg):
    """พิมพ์ข้อความ และเก็บลงไฟล์ log.txt"""
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT_DIR, "log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


# =====================================================================
# 2) เตรียมข้อมูล
# =====================================================================
def fill_short_gaps(x):
    """เติมค่าว่างด้วยค่าล่าสุดที่มี (forward-fill) เฉพาะช่องว่างที่ยาวรวมไม่เกิน MAX_FILL_STEPS
    ช่องว่างที่ยาวกว่านั้นปล่อยว่างทั้งช่วง -> window ที่ครอบช่วงนั้นจะถูกข้าม
    ไม่ใช้ค่าหลังช่องว่าง จึงไม่มีข้อมูลจากอนาคตรั่วเข้ามา"""
    filled = x.ffill()
    for c in x.columns:
        missing = x[c].isna()
        gap_len = missing.groupby((~missing).cumsum()).transform("sum")   # ความยาวช่องว่างที่แถวนี้อยู่
        short = missing & (gap_len <= MAX_FILL_STEPS)
        x[c] = x[c].mask(short, filled[c])
    return x


def load_inputs(df):
    """input ของโมเดล (ภายนอกทั้งหมด): ฝุ่น, อุณหภูมิ, ความชื้น, ความกดอากาศ, ลม, ฝน, เวลาของวัน, ฤดู"""
    x = df[[OUT_PM, "out_temp", "out_humid", "Bar", "Wind_Speed", "Rain"]].copy()
    x = x.rename(columns={OUT_PM: "out_pm25"})

    # ลมเป็นเวกเตอร์ u, v (ทิศเป็นองศาเอาเข้าโมเดลตรง ๆ ไม่ได้ เพราะ 0 กับ 360 คือทิศเดียวกัน)
    # ทิศว่าง = ลมสงบ -> u, v = 0
    angle = np.deg2rad(df["Wind_Dir"].map(WIND_DIR_DEG))
    has_wind = df["Wind_Speed"].notna()
    x["wind_u"] = (df["Wind_Speed"] * np.sin(angle)).fillna(0).where(has_wind)
    x["wind_v"] = (df["Wind_Speed"] * np.cos(angle)).fillna(0).where(has_wind)

    # เติมช่องว่างสั้น ๆ (ยาวรวมไม่เกิน 30 นาที) ด้วยค่าล่าสุด
    x = fill_short_gaps(x)

    # เวลาของวันและฤดู
    times = df.index
    hour = times.hour + times.minute / 60
    x["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    x["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    season = times.month.map(SEASON_OF_MONTH)
    for s in range(3):
        x[f"season_{s}"] = np.asarray(season == s, dtype=float)
    return x


def load_target(times):
    """ค่าที่ต้องทำนาย จากไฟล์ target บนตารางเวลาเดียวกับ input
    (ค่าที่เชื่อไม่ได้ เช่น ข้อมูล < 60 วินาที หรือ > 500 ถูกตั้งเป็นค่าว่างไว้แล้วตอนสร้างไฟล์; ไม่เติมค่า)"""
    t = pd.read_csv(TARGET_FILE, parse_dates=["datetime"], index_col="datetime")
    return t[TARGET].reindex(times).values.astype(np.float32)


def make_targets(y):
    """Y[t, k] = PM2.5 ที่เวลา t + 5*(k+1) นาที"""
    Y = np.full((len(y), HORIZON), np.nan, np.float32)
    for k in range(HORIZON):
        Y[: len(y) - k - 1, k] = y[k + 1:]
    return Y


def load_data():
    df = pd.read_csv(INPUT_FILE, parse_dates=["datetime"], index_col="datetime")
    x = load_inputs(df)
    Y = make_targets(load_target(df.index))
    return {"times": df.index, "X": x.values.astype(np.float32), "Y": Y,
            "features": list(x.columns)}


# =====================================================================
# 3) แบ่งข้อมูล  Development (train/validation) | Test
# =====================================================================
def usable_times(data, seq_len):
    """ตำแหน่งเวลา t ที่ใช้เป็นตัวอย่างได้: input ย้อนหลัง seq_len step ไม่มี NaN
    และมีค่าจริงอย่างน้อย 1 step ใน 1 ชม. ข้างหน้า"""
    X, Y = data["X"], data["Y"]
    n_bad = np.concatenate([[0], np.cumsum(np.isnan(X).any(axis=1))])
    t = np.arange(seq_len - 1, len(X))
    window_clean = (n_bad[t + 1] - n_bad[t + 1 - seq_len]) == 0
    has_target = ~np.isnan(Y[t]).all(axis=1)
    return t[window_clean & has_target]


def dev_test_split(data, t):
    """Development = ค่าที่ต้องทำนายทุก step อยู่ก่อน TEST_START
    Test = เวลาที่ทำนายอยู่ตั้งแต่ TEST_START เป็นต้นไป (ค่าเป้าหมายไม่ทับกับ Development)"""
    now = data["times"][t]
    last_target = now + pd.Timedelta(minutes=5 * HORIZON)
    dev_t = t[last_target < pd.Timestamp(TEST_START)]
    test_t = t[now >= pd.Timestamp(TEST_START)]
    return dev_t, test_t


def time_series_folds(dev_t):
    """TimeSeriesSplit 5 fold: train = ช่วงก่อนหน้า, validation = ช่วงถัดไป (เว้นช่องว่าง GAP)"""
    tss = TimeSeriesSplit(n_splits=N_FOLDS, gap=GAP)
    return [(dev_t[tr], dev_t[va]) for tr, va in tss.split(dev_t)]


def early_stop_split(train_t):
    """กันส่วนท้ายสุด 10% ของ train ไว้สำหรับ early stopping (ไม่แตะ validation ของ fold)"""
    cut = int(len(train_t) * (1 - EARLY_STOP_FRACTION))
    return train_t[:cut], train_t[cut:]


# =====================================================================
# 4) โมเดล
# =====================================================================
class MultiStepLSTM(nn.Module):
    def __init__(self, n_features, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True)
        self.out = nn.Linear(hidden_size, HORIZON)       # ออก 12 ค่าพร้อมกัน

    def forward(self, x):                                # x: (batch, seq_len, n_features)
        h, _ = self.lstm(x)
        return self.out(h[:, -1, :])                     # ใช้ hidden state ของ step สุดท้าย


def get_windows(X, t, seq_len):
    """ดึง input ย้อนหลัง X[t-seq_len+1 .. t] ของทุก t -> (len(t), seq_len, n_features)"""
    offsets = torch.arange(-seq_len + 1, 1, device=X.device)
    return X[torch.as_tensor(t, device=X.device)[:, None] + offsets]


def rows(Y, t):
    """Y[t] โดยแปลงตำแหน่งเป็น tensor บนอุปกรณ์เดียวกับ Y"""
    return Y[torch.as_tensor(t, device=Y.device)]


def masked_mse(pred, target):
    """MSE เฉพาะ step ที่มีค่าจริง (บาง step เป็น NaN ได้)"""
    has_value = ~torch.isnan(target)
    return ((pred - torch.nan_to_num(target))[has_value] ** 2).mean()


# =====================================================================
# 5) การเทรน
# =====================================================================
def fit_scaler(data, train_t):
    """ค่า mean/std จาก train เท่านั้น"""
    return {"x_mean": np.nanmean(data["X"][train_t], axis=0),
            "x_std": np.nanstd(data["X"][train_t], axis=0) + 1e-6,
            "y_mean": float(np.nanmean(data["Y"][train_t])),
            "y_std": float(np.nanstd(data["Y"][train_t])) + 1e-6}


def scale_x(data, sc):
    x = np.nan_to_num((data["X"] - sc["x_mean"]) / sc["x_std"]).astype(np.float32)
    return torch.from_numpy(x).to(DEVICE)


def scale_y(data, sc):
    return torch.from_numpy(((data["Y"] - sc["y_mean"]) / sc["y_std"]).astype(np.float32)).to(DEVICE)


def train_one_epoch(model, optimizer, X, Y, train_t, params, shuffle_seed):
    model.train()
    order = np.random.default_rng(shuffle_seed).permutation(train_t)
    losses = []
    for i in range(0, len(order), params["batch_size"]):
        batch = order[i:i + params["batch_size"]]
        optimizer.zero_grad()
        loss = masked_mse(model(get_windows(X, batch, params["seq_len"])), rows(Y, batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # กัน gradient ระเบิด
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses))


def evaluate_loss(model, X, Y, t, seq_len):
    model.eval()
    losses = []
    with torch.no_grad():
        for i in range(0, len(t), EVAL_BATCH):
            batch = t[i:i + EVAL_BATCH]
            losses.append(masked_mse(model(get_windows(X, batch, seq_len)), rows(Y, batch)).item())
    return float(np.mean(losses))


def save_checkpoint(path, model, optimizer, state):
    """บันทึกการเทรนที่ค้างอยู่ (เขียนไฟล์ชั่วคราวก่อน แล้วค่อยเปลี่ยนชื่อ ไฟล์จึงไม่เสียแม้ไฟดับ)"""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "state": state},
               path + ".tmp")
    os.replace(path + ".tmp", path)


def load_checkpoint(path, model, optimizer):
    ckpt = torch.load(path, weights_only=False, map_location=DEVICE)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt["state"]


def train_model(data, params, train_t, stop_t, seed, ckpt_path, n_epochs=MAX_EPOCHS):
    """เทรน 1 โมเดล
      stop_t  = ข้อมูลสำหรับ early stopping (ถ้าเป็น None จะเทรนครบ n_epochs)
      คืนค่า (model, scaler, best_epoch); ถ้ามี checkpoint ค้างอยู่จะเทรนต่อจาก epoch นั้น"""
    sc = fit_scaler(data, train_t)
    X, Y = scale_x(data, sc), scale_y(data, sc)

    torch.manual_seed(seed)
    model = MultiStepLSTM(X.shape[1], params["hidden_size"], params["num_layers"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    state = {"epoch": 0, "best_loss": float("inf"), "bad_epochs": 0, "best_epoch": 0, "best_weights": None}

    if os.path.exists(ckpt_path):
        state = load_checkpoint(ckpt_path, model, optimizer)
        log(f"      เทรนต่อจาก epoch {state['epoch']}")

    while state["epoch"] < n_epochs and state["bad_epochs"] < PATIENCE:
        start = time.time()
        train_loss = train_one_epoch(model, optimizer, X, Y, train_t, params,
                                     shuffle_seed=seed * 1000 + state["epoch"])
        state["epoch"] += 1
        msg = ""

        if stop_t is not None:
            stop_loss = evaluate_loss(model, X, Y, stop_t, params["seq_len"])
            if not np.isfinite(stop_loss):                       # เทรนพัง (loss เป็น NaN/inf)
                state["bad_epochs"] = PATIENCE
            elif stop_loss < state["best_loss"] - 1e-4:          # ดีขึ้น -> จำน้ำหนักไว้
                state.update(best_loss=stop_loss, bad_epochs=0, best_epoch=state["epoch"],
                             best_weights={k: v.clone() for k, v in model.state_dict().items()})
            else:
                state["bad_epochs"] += 1
            msg = f"  early_stop_loss={stop_loss:.4f}  ไม่ดีขึ้น {state['bad_epochs']}/{PATIENCE}"

        save_checkpoint(ckpt_path, model, optimizer, state)
        log(f"      epoch {state['epoch']:3d}  train={train_loss:.4f}{msg}  ({time.time() - start:.1f}s)")

    if state["best_weights"] is not None:
        model.load_state_dict(state["best_weights"])
    return model, sc, state["best_epoch"]


def predict(model, sc, data, t, seq_len):
    """ทำนาย -> (len(t), 12) หน่วย ug/m3"""
    X = scale_x(data, sc)
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(t), EVAL_BATCH):
            preds.append(model(get_windows(X, t[i:i + EVAL_BATCH], seq_len)).cpu().numpy())
    return np.clip(np.concatenate(preds) * sc["y_std"] + sc["y_mean"], 0, None)


def save_npz(path, **arrays):
    """บันทึกแบบปลอดภัย (ไฟล์ชั่วคราว -> เปลี่ยนชื่อ)"""
    np.savez(path[:-4] + "_tmp.npz", **arrays)
    os.replace(path[:-4] + "_tmp.npz", path)


# =====================================================================
# 6) การวัดผล
# =====================================================================
def error_metrics(y, p, prefix=""):
    """RMSE / MAE"""
    keep = ~np.isnan(y)
    err = p[keep] - y[keep]
    if len(err) == 0:
        return {prefix + "n": 0, prefix + "RMSE": np.nan, prefix + "MAE": np.nan}
    return {prefix + "n": len(err),
            prefix + "RMSE": float(np.sqrt(np.mean(err ** 2))),
            prefix + "MAE": float(np.mean(np.abs(err)))}


def metrics_by_case(y, p):
    """ทั้งหมด + ช่วงปกติ (<= 55.5) + ช่วง extreme (> 55.5 -> tail_)"""
    y, p = y.ravel(), p.ravel()
    normal = y <= EXTREME                      # NaN จะเป็น False ทั้งสองกรณี
    extreme = y > EXTREME
    return {**error_metrics(y, p),
            **error_metrics(y[normal], p[normal], "normal_"),
            **error_metrics(y[extreme], p[extreme], "tail_")}


def report_by_step(Y, P):
    """ตารางผลแยกทุก step (5, 10, ..., 60 นาที) + แถวรวมทุก step"""
    rows = [{"step": k + 1, "minutes_ahead": 5 * (k + 1), **metrics_by_case(Y[:, k], P[:, k])}
            for k in range(HORIZON)]
    rows.append({"step": "all", "minutes_ahead": "5-60", **metrics_by_case(Y, P)})
    return pd.DataFrame(rows)


# =====================================================================
# 7) Random search + TimeSeriesSplit (ใช้เฉพาะ Development)
# =====================================================================
def sample_params(rng):
    return {name: choices[rng.integers(len(choices))] for name, choices in PARAM_SPACE.items()}


def run_trial(data, params, run_dir):
    """เทรน/ทำนาย 5 fold ของ 1 ชุด hyperparameter -> (เวลา validation, ค่าทำนาย, best_epoch ของแต่ละ fold)
    ผลแต่ละ fold เก็บเป็นไฟล์ foldK.npz -> ถ้าคอมดับ fold ที่เสร็จแล้วจะไม่ถูกเทรนซ้ำ"""
    os.makedirs(run_dir, exist_ok=True)
    dev_t, _ = dev_test_split(data, usable_times(data, params["seq_len"]))
    all_t, all_p, best_epochs = [], [], []

    for k, (train_t, val_t) in enumerate(time_series_folds(dev_t), 1):
        fold_file = os.path.join(run_dir, f"fold{k}.npz")
        ckpt_file = os.path.join(run_dir, f"fold{k}_training.pt")

        if not os.path.exists(fold_file):
            fit_t, stop_t = early_stop_split(train_t)
            log(f"    fold {k}/{N_FOLDS}: train {data['times'][fit_t[0]]:%Y-%m-%d}..{data['times'][fit_t[-1]]:%Y-%m-%d}"
                f" ({len(fit_t)})  validation {data['times'][val_t[0]]:%Y-%m-%d}..{data['times'][val_t[-1]]:%Y-%m-%d}"
                f" ({len(val_t)})")
            model, sc, best_epoch = train_model(data, params, fit_t, stop_t, SEED, ckpt_file)
            P = predict(model, sc, data, val_t, params["seq_len"])
            save_npz(fold_file, t=val_t, P=P, best_epoch=best_epoch)
            os.remove(ckpt_file)
            m = metrics_by_case(data["Y"][val_t], P)
            log(f"    fold {k}: RMSE={m['RMSE']:.3f}  normal RMSE={m['normal_RMSE']:.3f}  "
                f"tail RMSE={m['tail_RMSE']:.3f}  best_epoch={best_epoch}")

        saved = np.load(fold_file)
        all_t.append(saved["t"])
        all_p.append(saved["P"])
        best_epochs.append(int(saved["best_epoch"]))
    return np.concatenate(all_t), np.concatenate(all_p), best_epochs


def finished_trials(trials_file):
    if not os.path.exists(trials_file):
        return set()
    return set(pd.read_csv(trials_file)["trial"])


def random_search(data):
    trials_file = os.path.join(OUT_DIR, "search_trials.csv")
    rng = np.random.default_rng(SEED)
    all_params = [sample_params(rng) for _ in range(N_TRIALS)]   # seed เดิม -> ได้ชุดเดิมทุกครั้ง
    done = finished_trials(trials_file)
    log(f"[Search] Development {DATA_START}..{TEST_START} (ไม่รวม), {N_TRIALS} trials x {N_FOLDS} folds, "
        f"เสร็จแล้ว {len(done)} trials")

    for trial, params in enumerate(all_params, 1):
        if trial in done:
            continue
        log(f"\n[Trial {trial}/{N_TRIALS}] {params}")
        t, P, best_epochs = run_trial(data, params, os.path.join(OUT_DIR, "search", f"trial{trial:03d}"))
        m = metrics_by_case(data["Y"][t], P)

        row = {"trial": trial, **params, "params_json": json.dumps(params),
               "final_epochs": max(1, int(np.median(best_epochs))), **m}
        pd.DataFrame([row]).to_csv(trials_file, mode="a", index=False,
                                   header=not os.path.exists(trials_file))
        log(f"[Trial {trial}] validation RMSE (5 นาที, ทุก step) = {m['RMSE']:.4f}")

    trials = pd.read_csv(trials_file).sort_values("RMSE")
    trials.to_csv(trials_file, index=False)
    best = trials.iloc[0]
    with open(os.path.join(OUT_DIR, "best_params.json"), "w") as f:
        json.dump({"trial": int(best["trial"]), "validation_RMSE": float(best["RMSE"]),
                   "final_epochs": int(best["final_epochs"]),
                   "params": json.loads(best["params_json"])}, f, indent=2)
    log(f"\nชุดที่ดีที่สุด: trial {int(best['trial'])}  RMSE={best['RMSE']:.4f}  {best['params_json']}")


# =====================================================================
# 8) เทรนด้วย Development ทั้งหมด แล้ววัดผลบน Test (unseen)
# =====================================================================
def save_predictions(data, t, P, path):
    cols = [f"t+{5 * (k + 1)}min" for k in range(HORIZON)]
    df = pd.concat([pd.DataFrame(data["Y"][t], columns=["actual_" + c for c in cols]),
                    pd.DataFrame(P, columns=["pred_" + c for c in cols])], axis=1)
    df.index = data["times"][t]
    df.sort_index().to_csv(path, float_format="%.3f")


def train_and_test(data):
    """โมเดลสุดท้ายเทรนกับ Development ทั้งหมด (ไม่มีชุด early stopping)
    จำนวน epoch = ค่ากลางของ best_epoch จาก 5 fold ของ trial ที่ดีที่สุด"""
    with open(os.path.join(OUT_DIR, "best_params.json")) as f:
        best = json.load(f)
    params, n_epochs = best["params"], best["final_epochs"]
    dev_t, test_t = dev_test_split(data, usable_times(data, params["seq_len"]))
    test_dir = os.path.join(OUT_DIR, "test")
    os.makedirs(test_dir, exist_ok=True)
    log(f"\n[Test] {params}  epochs={n_epochs}\n"
        f"  train (Development) = {len(dev_t)} ตัวอย่าง  |  test (unseen) = {len(test_t)} ตัวอย่าง "
        f"{data['times'][test_t[0]]:%Y-%m-%d}..{data['times'][test_t[-1]]:%Y-%m-%d}")

    reports = []
    for seed in range(TEST_SEEDS):
        pred_file = os.path.join(test_dir, f"test_pred_seed{seed}.npz")
        if not os.path.exists(pred_file):
            log(f"  seed {seed}")
            ckpt_file = os.path.join(test_dir, f"seed{seed}_training.pt")
            model, sc, _ = train_model(data, params, dev_t, None, seed, ckpt_file, n_epochs=n_epochs)
            torch.save({"state_dict": model.state_dict(), "params": params, "scaler": sc,
                        "features": data["features"], "target": TARGET, "horizon": HORIZON},
                       os.path.join(test_dir, f"lstm_multistep_{TARGET}_seed{seed}.pth"))
            save_npz(pred_file, P=predict(model, sc, data, test_t, params["seq_len"]))
            os.remove(ckpt_file)

        P = np.load(pred_file)["P"]
        report = report_by_step(data["Y"][test_t], P)
        report.to_csv(os.path.join(OUT_DIR, f"test_report_seed{seed}.csv"), index=False, float_format="%.4f")
        reports.append(report)
        if seed == 0:
            save_predictions(data, test_t, P, os.path.join(OUT_DIR, "test_predictions_seed0.csv"))

    summary = pd.concat(reports).drop(columns="minutes_ahead").groupby("step", sort=False).agg(["mean", "std"])
    summary.to_csv(os.path.join(OUT_DIR, "test_summary.csv"), float_format="%.4f")
    show = ["RMSE", "MAE", "normal_RMSE", "normal_MAE", "tail_RMSE", "tail_MAE", "tail_n"]
    log("\nผลบน Test (unseen) ราย step (เฉลี่ยข้าม seed):\n"
        + summary.xs("mean", axis=1, level=1)[show].round(3).to_string())


# =====================================================================
# main
# =====================================================================
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 4)
    log(f"อุปกรณ์ที่ใช้เทรน: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))
    data = load_data()

    if mode in ("search", "all"):
        random_search(data)
    if mode in ("test", "all"):
        train_and_test(data)


if __name__ == "__main__":
    main()
