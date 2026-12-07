train_RNN - Multi-step RNN ทำนาย PM2.5 (P95) ภายในห้อง supat ล่วงหน้า 1 ชั่วโมง จากข้อมูลภายนอก
====================================================================================

ไฟล์ในโฟลเดอร์
  RNN.py          โค้ดโมเดล (จูน + เทรน + ทดสอบ)
  plot_test.py    วาดกราฟผล Test
  data/final_data.csv            input (ภายนอก) ราย 5 นาที
        out_pm25_p95, out_temp, out_humid  <- merged_daily (เซนเซอร์ภายนอก)
        Bar, Wind_Speed, Wind_Dir, Rain    <- meteorology
  data/indoor_pm25_5min_p95.csv  target (ภายใน) P95 ฝุ่นห้อง supat (cleaned/ห้องsupat)

  ทั้งสองไฟล์เป็นตารางครบทุก 5 นาที 2025-05-01 00:05 .. 2026-06-01 00:00 (114,048 แถว)
  ช่วงที่ไม่มีข้อมูลเป็นช่องว่าง (ไม่ข้ามแถว)
  ไฟล์สร้างจาก ../data_prep/build_final_data.py และ ../data_prep/build_indoor_supat.py

การแบ่งข้อมูล
  Development  2025-05-01 .. 2026-04-30   จูน hyperparameter (TimeSeriesSplit 5 fold) + เทรนโมเดลสุดท้าย
  Test         2026-05-01 .. 2026-05-31   วัดผลครั้งเดียวตอนท้าย

ติดตั้ง
  pip install torch numpy pandas scikit-learn matplotlib
  (เวอร์ชันที่ทดสอบ: torch 2.14, numpy 2.4, pandas 2.3, scikit-learn 1.8)

วิธีรัน (เปิด terminal ในโฟลเดอร์นี้)
  python RNN.py search    จูน hyperparameter (random search 50 trial x 5 fold)
  python RNN.py test      เทรนโมเดลสุดท้ายแล้ววัดผลบน Test (พ.ค. 2026)
  python RNN.py           ทำทั้งสองขั้นต่อกัน
  python plot_test.py     วาดกราฟผล Test

ผลลัพธ์จะอยู่ที่ results_supat/P95/
กด Ctrl+C หยุดได้ รันคำสั่งเดิมอีกครั้งจะทำต่อจากที่ค้างไว้
(ถ้าเปลี่ยนข้อมูลหรือการตั้งค่า ต้องลบ/ย้าย results_supat/P95/ ก่อน ไม่งั้นจะใช้ผลเดิมต่อ)


บันทึกการเปลี่ยนแปลง
--------------------
[2026-11-21] เพิ่มข้อมูล พ.ค. 2026 และใช้แค่ P95
  1. เพิ่มข้อมูลเดือน พ.ค. 2026 (merged_daily, meteorology, ห้อง supat)
     - Test เปลี่ยนจาก เม.ย. 2026 เป็น พ.ค. 2026 ; เม.ย. ย้ายไปอยู่ใน Development
  2. เหลือแค่ P95
     - input: ตัด out_pm25_mean, out_pm25_p75, n_seconds ออก
     - target: ตัด mean, P70, P75, P80, size ออก
     - ไฟล์ target เปลี่ยนชื่อเป็น indoor_pm25_5min_p95.csv (ไฟล์เดิม indoor_pm25_5min_mean_p70_p75_p80_p95.csv ลบแล้ว)
       คอลัมน์เวลาเปลี่ยนชื่อจาก window_end เป็น datetime ให้ตรงกับ final_data
  3. คัดค่าที่เชื่อไม่ได้ตั้งแต่ตอนสร้างไฟล์ (เดิม target คัดใน RNN.py)
     - ช่วง 5 นาทีที่มีข้อมูล < 60 วินาที -> ค่าว่าง
     - P95 > 500 -> ค่าว่าง
     - ไฟล์ target เป็นตารางครบทุก 5 นาทีแล้ว (เดิมช่วงที่ไม่มีข้อมูลไม่มีแถว)
  4. แก้การเติมค่าว่างใน input (RNN.py: fill_short_gaps)
     - เดิม: x.interpolate(limit=6) ลากเส้นตรงระหว่างค่าก่อน-หลังช่องว่าง
         ปัญหา 1: ช่องว่างที่ยาวเกิน 30 นาทีก็ถูกเติม 6 ช่องแรก
         ปัญหา 2: ใช้ค่าหลังช่องว่าง (ข้อมูลจากอนาคต) ซึ่งตอนใช้งานจริงยังไม่มี
     - ใหม่: เติมด้วยค่าล่าสุดที่มี (forward-fill) เฉพาะช่องว่างที่ยาวรวมไม่เกิน 6 step (30 นาที)
             ช่องว่างที่ยาวกว่านั้นปล่อยว่างทั้งช่วง -> window ที่ครอบช่วงนั้นถูกข้าม
     - target ไม่เติมค่าเหมือนเดิม (step ที่ว่างไม่นับใน loss)
  หมายเหตุข้อมูล พ.ค. 2026:
     - merged_daily ขาดวันที่ 20
     - meteorology ขาด 4-5 และ 21-25 พ.ค. ทั้งวัน, ขาดบางส่วน 3, 6, 20, 26 พ.ค.
     - จำนวนตัวอย่าง Test จึงน้อยกว่าเดือนอื่น (seq_len 36: Test 5,206 / Development 73,446)
  5. ขยายช่วงค้นหา hyperparameter (RNN.py: N_TRIALS, PARAM_SPACE)
     - N_TRIALS     30 -> 50
     - hidden_size  [16, 32, 64, 128]  ->  [16, 32, 64, 128, 256]
     - num_layers   [1, 2, 3]          ->  [1, 2, 3, 4, 5]
     - batch_size   [128, 256, 512]    ->  [32, 64, 128, 256, 512, 1024]
     - seq_len, learning_rate, weight_decay เหมือนเดิม
     - ข้อควรรู้: เวลาเทรนนานขึ้นมาก (รอบก่อน 30 trial ~8 ชม.) โดยเฉพาะ batch เล็กและโมเดลใหญ่
                 nn.RNN 4-5 ชั้นมักเทรนยาก (gradient หาย) อาจได้ผลไม่ดี
  6. ตัด bias (normal_bias, tail_bias) ออกจากการวัดผล เหลือ RMSE และ MAE (รวม / ปกติ / extreme)
     - plot_test.py: รูปที่ 3 เปลี่ยนแผง tail-bias เป็น MAE ทุกช่วง
     - plot_test.py: รูปที่ 2 เปลี่ยนเป็นซูมรายวันทุกวันใน Test -> plots/2_daily/
     - search_trials.csv และ log.txt ของรอบเทรนนี้ยังมีค่า bias อยู่ (บันทึกไว้ก่อนแก้)

รุ่นเก่าที่ target ผิด (ใช้ merged_daily ซึ่งเป็นฝุ่นภายนอก) อยู่ที่ ../RNN_Old ไม่ควรใช้
