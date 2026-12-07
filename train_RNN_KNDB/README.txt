train_RNN_KNDB - Multi-step RNN ทำนาย PM2.5 (P95) ภายในห้อง KNDB ล่วงหน้า 1 ชั่วโมง จากข้อมูลภายนอก
====================================================================================
คัดลอกจาก ../train_RNN (ห้อง supat) ต่างกันแค่
  - target = ห้อง KNDB  (data/indoor_kndb_pm25_5min_p95.csv)
  - ผลลัพธ์ไปที่ results_kndb/P95/
  - เทรนบน GPU ถ้ามี (DEVICE ใน RNN.py) ; ตอนประเมิน/ทำนายใช้ batch 1024 (EVAL_BATCH) ไม่มีผลต่อผลลัพธ์
เหมือนกันทุกอย่าง: input ภายนอก, การเติมค่าว่าง, การแบ่ง Development/Test, PARAM_SPACE, N_TRIALS 50,
                  TimeSeriesSplit 5 fold, early stopping, SEED, TEST_SEEDS 3, ตัวชี้วัด
เทียบกับ ../train_LSTM_KNDB ต่างกันแค่ nn.RNN <-> nn.LSTM
หมายเหตุ: RNN ห้อง supat เทรนบน CPU, ห้อง KNDB เทรนบน GPU -> ตัวเลขอาจต่างเล็กน้อยจากการคำนวณ

ไฟล์ในโฟลเดอร์ (ยกทั้งโฟลเดอร์ไปเครื่องอื่นได้เลย)
  RNN.py          โค้ดโมเดล (จูน + เทรน + ทดสอบ)
  plot_test.py    วาดกราฟผล Test
  analysis/correlation.py   cross-/auto-correlation ฝุ่นนอก vs ฝุ่นห้อง KNDB (ยังไม่ได้รัน)
  data/final_data.csv                   input (ภายนอก) ราย 5 นาที  2025-05-01 00:05 .. 2026-06-01 00:00
  data/indoor_kndb_pm25_5min_p95.csv    target (ภายใน) P95 ฝุ่นห้อง KNDB
        สร้างจาก cleaned/ห้องKNDB ด้วย  python data_prep/build_indoor_supat.py kndb
        ช่วง 5 นาทีที่มีข้อมูล < 60 วินาที หรือ P95 > 500 -> ค่าว่าง ; มีค่า 106,099 จาก 114,048 แถว
        (วันที่ 2025-12-20 ถูกตั้งเป็นค่าว่างตั้งแต่ขั้น clean เพราะมีข้อมูลแค่ ~54 นาที)

การแบ่งข้อมูล
  Development  2025-05-01 .. 2026-04-30   (seq_len 24: 82,867 ตัวอย่าง)
  Test         2026-05-01 .. 2026-05-31   (seq_len 24: 5,361 ตัวอย่าง)

ติดตั้งบนเครื่องที่จะเทรน (Windows + การ์ด NVIDIA) - เหมือน ../train_LSTM/README.txt
  1) nvidia-smi  ดู "CUDA Version"
  2) CUDA >= 13.0 : pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
     CUDA 12.6-12.x: pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
  3) pip install numpy pandas scikit-learn matplotlib
  4) python -c "import torch; print(torch.cuda.is_available())"   ต้องได้ True

วิธีรัน (เปิด terminal ในโฟลเดอร์นี้)
  python RNN.py            search + test
  python plot_test.py      วาดกราฟผล Test
  python plot_test.py "2026-05-01 12:00" "2026-05-02 12:00"   ซูมช่วงที่กำหนด
กด Ctrl+C หยุดได้ รันคำสั่งเดิมอีกครั้งจะทำต่อจากที่ค้างไว้ (บรรทัดแรกของ log.txt บอกว่าใช้ cuda หรือ cpu)
