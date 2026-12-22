# Monte Carlo option pricing | Day 1

เราจะเทียบราคา European call จาก Monte Carlo กับ Black-Scholes โดยใช้ข้อมูลชุดเดียวกัน วันนี้เก็บข้อมูลและตรวจความพร้อม ยังไม่มีการสุ่มหรือคำนวณราคา

## รันจากสำเนาใหม่

ติดตั้ง [uv](https://docs.astral.sh/uv/) แล้วเปิด PowerShell ในโฟลเดอร์ repo

```powershell
uv sync --frozen
uv run --frozen python scripts/check_data.py
```

Python 3.12.16, pandas 3.1.2, NumPy 2.5.5, yfinance 1.9.0 ใช้ uv 0.14.0 สร้าง uv.lock ซึ่งระบุเวอร์ชันของ dependencies ทั้งหมด
เมื่อมี .venv แล้ว รันแบบออฟไลน์ได้ด้วยคำสั่งนี้

```powershell
.\.venv\Scripts\python.exe scripts/check_data.py
```

## อ่านข้อมูลทีละขั้น

1. เปิด scripts/download_data.py ดู START และ END เราเลือกปี 2024–2025 เพื่อทดลองเปรียบเทียบช่วงย้อนหลังหนึ่งปีกับสองปีได้ภายหลัง กำหนด END เป็น 2026-01-01 เพราะขอบขวาไม่นับรวม
2. ดู [BRK-B](https://finance.yahoo.com/quote/BRK-B/history/) ใน data/raw/BRK-B_2024_2025.csv มี 502 แถว เก็บ Close และ Adj Close แยกกันด้วย auto_adjust=False ราคา Close วันที่ 31 ธ.ค. 2025 เท่ากับ 502.65 USD เมื่อปัดสองตำแหน่ง
3. ดู [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO) จาก Federal Reserve Board ผ่าน FRED เป็นผลตอบแทน Treasury อายุ 3 เดือนที่เสนอแบบ investment basis ในหน่วยเปอร์เซ็นต์ต่อปี วันประเมินมีค่า 3.67% ต้องกำหนดวิธีแปลงก่อนใช้เป็นดอกเบี้ยทบต้นต่อเนื่อง ข้อมูลที่ดาวน์โหลดภายหลังอาจผ่านการแก้ไขย้อนหลัง
4. เปิด scripts/check_data.py ดูการตรวจ SHA-256 กับ data/metadata.json เพื่อยืนยันว่าไฟล์ตรงกับสำเนาที่บันทึกไว้ แล้วตรวจวันที่ซ้ำ การเรียงลำดับ ขอบเขตเวลาและราคาปิด ยังไม่ได้ตรวจกับปฏิทินตลาดครบทุกวัน
5. ลองอธิบายว่าเหตุใด FRED มี 523 แถว แต่มีค่าเพียง 499 วัน ถ้าลบวันหุ้นทุกวันที่ไม่มีดอกเบี้ย จะกระทบการคำนวณผลตอบแทนรายวันอย่างไร

## ทดลองดึงใหม่

```powershell
uv run --frozen python scripts/download_data.py
git status --short
```

สำเนาใหม่พร้อม metadata อยู่ใน data/refresh/ ตามเวลา UTC และ Git จะข้ามโฟลเดอร์นี้ การรันปกติใช้ data/raw/ เสมอ สำเนาอ้างอิงดึง 22 ธ.ค. 2026 UTC เก็บค่าที่ได้จากผู้ให้บริการโดยจัดรูปแบบวันที่เป็น Date และคัดเฉพาะช่วงศึกษา

## บันทึกการใช้ AI

Codex ช่วยตั้งค่า environment เขียนสคริปต์และรันการตรวจข้อมูลเบื้องต้น ตัวอย่างการตรวจคือเทียบจำนวนแถวกับจำนวนค่าที่มีจริงใน FRED และคงช่องว่าง 24 จุดไว้เพื่อศึกษาต่อ ยังไม่มีการใช้ random seed ในขั้นนี้
