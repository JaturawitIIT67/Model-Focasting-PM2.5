train_LSTM - Multi-step LSTM ทำนาย PM2.5 (P95) ภายในห้อง supat ล่วงหน้า 1 ชั่วโมง จากข้อมูลภายนอก
====================================================================================
ใช้เทียบกับ ../train_RNN (RNN) ในงานวิจัย
คัดลอกมาจาก train_RNN ทุกอย่าง ต่างกันแค่
  - ชั้นโมเดล nn.RNN -> nn.LSTM (class MultiStepLSTM)
  - เทรนบน GPU ถ้ามี (DEVICE ใน LSTM.py) ; ตอนประเมิน/ทำนายใช้ batch 1024 (EVAL_BATCH) ไม่มีผลต่อผลลัพธ์
เหมือนกันทุกอย่าง: ข้อมูล, การเติมค่าว่าง, การแบ่ง Development/Test, PARAM_SPACE, N_TRIALS 50,
                  TimeSeriesSplit 5 fold, early stopping, SEED, TEST_SEEDS 3, ตัวชี้วัด
หมายเหตุ: RNN เทรนบน CPU, LSTM เทรนบน GPU -> ตัวเลขอาจต่างเล็กน้อยจากการคำนวณบน GPU (ไม่มีผลต่อการเทียบ)

ไฟล์ในโฟลเดอร์ (ยกทั้งโฟลเดอร์ไปเครื่องอื่นได้เลย ข้อมูลอยู่ในนี้ครบ)
  LSTM.py         โค้ดโมเดล (จูน + เทรน + ทดสอบ)
  plot_test.py    วาดกราฟผล Test
  data/final_data.csv            input (ภายนอก) ราย 5 นาที  2025-05-01 00:05 .. 2026-06-01 00:00
        out_pm25_p95, out_temp, out_humid  <- merged_daily (เซนเซอร์ภายนอก)
        Bar, Wind_Speed, Wind_Dir, Rain    <- meteorology
  data/indoor_pm25_5min_p95.csv  target (ภายใน) P95 ฝุ่นห้อง supat

การแบ่งข้อมูล
  Development  2025-05-01 .. 2026-04-30   จูน hyperparameter (TimeSeriesSplit 5 fold) + เทรนโมเดลสุดท้าย
  Test         2026-05-01 .. 2026-05-31   วัดผลครั้งเดียวตอนท้าย


ติดตั้งบนเครื่องที่จะเทรน (Windows + การ์ด NVIDIA)
--------------------------------------------------
1) ดูเวอร์ชัน CUDA ที่ไดรเวอร์รองรับ:   nvidia-smi    (ดูมุมขวาบน "CUDA Version")
2) ติดตั้ง PyTorch แบบ GPU (เลือกตามข้อ 1)
     CUDA Version >= 13.0 :  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
     CUDA Version 12.6-12.x:  pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
     (ถ้าต่ำกว่า 12.6 ให้อัปเดตไดรเวอร์การ์ดจอก่อน)
3) ไลบรารีอื่น:  pip install numpy pandas scikit-learn matplotlib
4) เช็กว่าเห็น GPU:  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
     ต้องได้ True และชื่อการ์ด (ถ้า False จะเทรนบน CPU ซึ่งช้ามาก)
เวอร์ชันที่ทดสอบ: torch 2.14.1+cu130, numpy 2.4, pandas 2.3, scikit-learn 1.8, Python 3.12

วิธีรัน (เปิด terminal ในโฟลเดอร์นี้)
  python LSTM.py search    จูน hyperparameter (random search 50 trial x 5 fold)
  python LSTM.py test      เทรนโมเดลสุดท้ายแล้ววัดผลบน Test (พ.ค. 2026)
  python LSTM.py           ทำทั้งสองขั้นต่อกัน
  python plot_test.py      วาดกราฟผล Test
  python plot_test.py "2026-05-01 12:00" "2026-05-02 12:00"   ซูมช่วงที่กำหนด

ผลลัพธ์จะอยู่ที่ results_supat/P95/   (บรรทัดแรกของ log.txt บอกว่าใช้ cuda หรือ cpu)
กด Ctrl+C หยุดได้ รันคำสั่งเดิมอีกครั้งจะทำต่อจากที่ค้างไว้ (ย้ายเครื่องกลางทางก็ได้ ยกโฟลเดอร์ไปทั้งก้อน)

เวลาที่ใช้ (ทดสอบบน RTX 3050 Laptop 4 GB, 1 epoch ของ fold ใหญ่สุด)
  seq 24,  hidden 64,  4 ชั้น, batch 64   ->  ~10 วินาที,   GPU 0.2 GB
  seq 288, hidden 256, 5 ชั้น, batch 32   ->  ~230 วินาที,  GPU 1.8 GB  (ชุดที่หนักที่สุด)
  ทั้ง search น่าจะใช้ประมาณ 1-2 วัน (RTX 2080 น่าจะเร็วกว่านี้ 1.5-2 เท่า)


บันทึกการเปลี่ยนแปลง
--------------------
[2026-11-24] สร้างจาก train_RNN (สถานะเดียวกับ train_RNN ข้อ 1-6 ใน ../train_RNN/README.txt)
  - nn.RNN -> nn.LSTM, เพิ่มการใช้ GPU, ชื่อไฟล์โมเดล lstm_multistep_P95_seedN.pth
  - plot_test.py: import LSTM แทน RNN, ป้ายกราฟเป็น LSTM
