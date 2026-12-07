r"""ช่วงเวลาที่ต้องตัดออกจาก PM2.5 ในห้อง supat เพราะเป็น spike จากกิจกรรมของคนในห้อง
(ไม่ใช่ฝุ่นจากภายนอก) - ผู้ใช้ระบุวันมาให้ เกิดราวช่วงเช้า 09-10 น. แต่เวลาไม่แน่นอน
จึงเผื่อเป็น EXCLUDE_START-EXCLUDE_END ของวันเหล่านั้น

ใช้:  from exclusions import human_spike_mask
      df.loc[human_spike_mask(df.index), "in_pm25"] = np.nan
"""
import re
import pandas as pd

EXCLUDE_START, EXCLUDE_END = "08:00", "11:00"   # ปรับความกว้างได้ที่นี่

# รูปแบบ: เดือน-ปี/วัน-วัน-...
HUMAN_SPIKE_DAYS_TEXT = """
5-2025/11-12-16-23-27-28-29
6-2025/5-6-9-10-11-12-13-16-17-25-30
7-2025/1-2-3-9-16-17-22-24-29-30-31
8-2025/1-5-7-15-19-20-21-22-25-26-28
9-2025/-2-3-4-5-9-10-11-12-17-22-30
10-2025/1-2-6-7-9-10-14-16-17-20-21-22-24-28-29-30-31
11-2025/3-4-10-26-27-28
12-2025/1-4-8-11-16-24-25-30
1-2026/7-8-12-14-16-22-23-30
2-2026/-2-9-13-17-18-19-20-23-24-25
3-2026/11-12-13-17-18-23-24-25-26-30-31
4-2026/-1-2-7-8-9-10-16-20-21-22-23-24-27-28-29-30
"""


def human_spike_days():
    days = set()
    for line in HUMAN_SPIKE_DAYS_TEXT.strip().splitlines():
        my, ds = line.split("/")
        m, y = map(int, my.split("-"))
        for dd in re.findall(r"\d+", ds):
            days.add(pd.Timestamp(y, m, int(dd)))
    return days


def human_spike_mask(index: pd.DatetimeIndex) -> pd.Series:
    """True = เวลาที่ต้องตัด (วันที่ระบุ และอยู่ในช่วง EXCLUDE_START-EXCLUDE_END รวมปลายทั้งสองด้าน)"""
    idx = pd.DatetimeIndex(index)
    in_day = idx.normalize().isin(list(human_spike_days()))
    t = idx.strftime("%H:%M")
    in_time = (t >= EXCLUDE_START) & (t <= EXCLUDE_END)
    return pd.Series(in_day & in_time, index=idx)
