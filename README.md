# Monte Carlo option pricing

เป้าหมายคือเปรียบเทียบราคา European call จาก Monte Carlo กับ Black–Scholes โดยใช้พารามิเตอร์ชุดเดียวกัน

ตอนนี้กำหนดค่าการทดลอง ดึงข้อมูล บันทึก Snapshot เพื่ออ่านซ้ำแบบออฟไลน์ ตรวจคุณภาพข้อมูล คำนวณค่าตั้งต้น และหาราคา call ด้วยสูตร Black–Scholes กับ Monte Carlo ทำ convergence study ทดสอบ hypothesis และบันทึกผลแต่ละรันได้แล้ว

## ตั้งค่าโปรเจกต์

ใช้ Python 3.12.16 ตาม `.python-version` และเปิด PowerShell ที่โฟลเดอร์โปรเจกต์
สำหรับเครื่องที่มี Python 3.12 และ pip ให้สร้าง environment ใหม่ครั้งแรกด้วยคำสั่งนี้

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

หากใช้ uv และมี .venv อยู่แล้ว ให้ใช้ `uv pip install -r requirements-dev.txt` แทน

- `requirements.txt` ระบุไลบรารีหลักและเวอร์ชันโดยตรง
- `requirements-dev.txt` อ่านรายการหลักแล้วเพิ่ม pytest สำหรับการทดสอบ

## วิธีทดสอบ

เทสต์ปกติใช้ข้อมูลจำลอง จึงรันได้โดยไม่ต้องเชื่อมต่ออินเทอร์เน็ตหลังติดตั้งแพ็กเกจแล้ว

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

หากต้องการตรวจการเชื่อมต่อกับ Yahoo Finance และ FRED จริง ให้รันอีกชุดแยกกัน

```powershell
.\.venv\Scripts\python.exe -m pytest -m integration -vs
```

## การดึงข้อมูล

ส่ง `ExperimentConfig()` ให้ทั้งสองฟังก์ชันเพื่อใช้ช่วงวันเดียวกัน ค่าเริ่มต้นเริ่ม 1 ม.ค. 2024 และสิ้นสุดก่อน 1 ม.ค. 2026

- `fetch_stock_history(config)` ดึง BRK-B จาก Yahoo Finance ผ่าน yfinance เก็บ Close และ Adj Close แยกกัน รวมข้อมูลปันผลและการแตกหุ้น ควรดึงทีละงานเพราะฟังก์ชันเปลี่ยนการตั้งค่าร่วมของ yfinance ชั่วคราวและคืนค่าเดิมเมื่อจบ
- `fetch_risk_free_rate(config)` อ่าน [DGS3MO จาก FRED](https://fred.stlouisfed.org/series/DGS3MO) ในหน่วยเปอร์เซ็นต์ต่อปี เก็บแถวที่ไม่มีค่าอัตราผลตอบแทนไว้ ยังไม่ได้แปลงเป็นอัตราทบต้นต่อเนื่อง

ทั้งสองฟังก์ชันคืน Pandas DataFrame และกำหนด timeout สำหรับคำขอไว้ 30 วินาที หากไม่มีแถวในช่วงที่ขอจะเกิด `ValueError` ส่วนข้อผิดพลาดเครือข่ายที่ตรวจจับได้จะเกิด `RuntimeError` พร้อมสาเหตุเดิม

## บันทึก Snapshot และโหลดกลับ

รันตัวอย่าง Python จากโฟลเดอร์โปรเจกต์เมื่อจะดึงข้อมูลใหม่ โปรแกรมสร้างโฟลเดอร์จากเวลา UTC และไม่เขียนทับ Snapshot เดิม

```python
from datetime import datetime, timezone
from pathlib import Path
from src.config import ExperimentConfig
from src.data_fetch import fetch_stock_history, fetch_risk_free_rate
from src.data_io import save_snapshot

config = ExperimentConfig()
prices = fetch_stock_history(config)
rates = fetch_risk_free_rate(config)
retrieved = datetime.now(timezone.utc)
folder = Path("data/raw") / retrieved.strftime("%Y%m%dT%H%M%S%fZ")
save_snapshot(prices, rates, config, folder, retrieved_at=retrieved)
print(folder)
```

การทดลองซ้ำให้ใส่ชื่อโฟลเดอร์เดิมแทน `<snapshot_id>` แล้วรันเฉพาะส่วนนี้โดยไม่ต้องเชื่อมต่ออินเทอร์เน็ต

```python
from pathlib import Path
from src.data_io import load_snapshot

prices, rates, metadata = load_snapshot(Path("data/raw/<snapshot_id>"))
print(metadata["retrieved_at_utc"], len(prices), len(rates))
```

แต่ละ Snapshot มี CSV สองไฟล์และ `metadata.json` เก็บวันที่ตามตลาดท้องถิ่นโดยตัดเวลาออก เก็บอัตราผลตอบแทนในหน่วยเปอร์เซ็นต์ต่อปี และคงค่าว่างไว้ การโหลดจะตรวจ SHA-256 จำนวนแถว ชื่อคอลัมน์ และช่วงวันที่เทียบกับ Metadata ก่อนคืนข้อมูล การตรวจนี้อาศัยสำเนา Metadata ที่เชื่อถือได้

Git ข้าม `data/raw/` ตาม .gitignore หากต้องการทำซ้ำบนเครื่องอื่นด้วยข้อมูลชุดเดิม ให้คัดลอกโฟลเดอร์ Snapshot ทั้งชุดไปด้วย การดาวน์โหลดใหม่อาจได้ข้อมูลที่ผู้ให้บริการแก้ไขย้อนหลัง

## ตรวจคุณภาพข้อมูล

หลังโหลด Snapshot แล้ว ส่งข้อมูลให้ `build_validation_report` โดยใช้ config เดียวกับการทดลอง

```python
from src.config import ExperimentConfig
from src.data_validation import build_validation_report

report = build_validation_report(prices, rates, ExperimentConfig())
print(report["passed"], report["stock"]["latest"], report["rates"]["latest"])
```

รายงานใช้เฉพาะแถวที่ลงวันที่ไม่เกิน `valuation_date` หากวันนั้นไม่มีอัตราผลตอบแทน จะใช้ค่าล่าสุดก่อนหน้าและบอกว่ามาจากวันไหน ค่าที่ผิด เช่น ราคาติดลบ ทำให้เกิด `ValueError` ส่วนวันซื้อขายที่ขาดหรือเกินจะแสดงในรายงานและทำให้ `passed` เป็น `False`

ฟังก์ชันนี้ไม่ได้ตัดตารางเดิม ขั้นคำนวณถัดไปต้องเรียก `select_as_of(prices, config.valuation_date)` ก่อนใช้ราคา

## คำนวณค่าตั้งต้นสำหรับตั้งราคา

`build_pricing_inputs` ตรวจข้อมูลแล้วคำนวณค่าที่ Black–Scholes และ Monte Carlo ใช้ร่วมกัน

```python
from src.config import ExperimentConfig
from src.features import build_pricing_inputs

inputs = build_pricing_inputs(prices, rates, ExperimentConfig())
print(inputs)
```

- `spot` คือ `Close` ล่าสุด ณ วันประเมิน และ `strike` คือ `spot × strike_ratio`
- `volatility` คือส่วนเบี่ยงเบนมาตรฐาน (หารด้วย n-1) ของ log return จาก `Adj Close` ตั้งแต่ `start_date` ถึงวันประเมิน คูณด้วย `sqrt(252)` ตาม `trading_days_per_year`
- `rate` แปลง DGS3MO จากเปอร์เซ็นต์ที่ทบต้นปีละสองครั้งเป็นอัตราทบต้นต่อเนื่องด้วย `2 × ln(1 + y/2)`
- `spot_date`, `rate_date` และ `return_count` บอกที่มาของตัวเลขสำหรับอ้างอิงในรายงาน

ถ้าวันซื้อขายขาดหรือเกิน ฟังก์ชันจะหยุดด้วย `ValueError` และบอกวันที่ โดยไม่เติมราคาเอง

## ราคา call จาก Black–Scholes

`black_scholes_call` หาราคา European call เพื่อใช้เป็นค่าอ้างอิงของ Monte Carlo

```python
from src.black_scholes import black_scholes_call

price = black_scholes_call(
    spot=inputs.spot,
    strike=inputs.strike,
    rate=inputs.rate,
    volatility=inputs.volatility,
    maturity_years=inputs.maturity_years,
    dividend_yield=inputs.dividend_yield,
)
```

`rate`, `volatility` และ `dividend_yield` เป็นทศนิยมต่อปี ค่าว่างหรือค่าอนันต์ และ `spot`, `strike`, `volatility` หรือ `maturity_years` ที่ไม่เป็นบวก ทำให้เกิด `ValueError`

## ราคา call จาก Monte Carlo

`monte_carlo_call` สุ่มราคาหุ้นวันหมดอายุภายใต้ risk-neutral measure แล้วเฉลี่ย payoff ที่คิดลดแล้ว

```python
import numpy as np

from src.monte_carlo import monte_carlo_call

config = ExperimentConfig()
estimate = monte_carlo_call(
    spot=inputs.spot,
    strike=inputs.strike,
    rate=inputs.rate,
    volatility=inputs.volatility,
    maturity_years=inputs.maturity_years,
    dividend_yield=inputs.dividend_yield,
    n_paths=config.n_paths,
    confidence_level=config.confidence_level,
    rng=np.random.default_rng(config.seed),
)
```

ผลลัพธ์มี `price`, `standard_error`, `ci_low` และ `ci_high` ผู้เรียกเป็นคนสร้างตัวสุ่ม จึงได้ผลเดิมเมื่อใช้ seed เดิม

## รันการทดลองทั้งหมด

คำสั่งนี้ใช้ Snapshot ในเครื่องและไม่ติดต่ออินเทอร์เน็ต

```powershell
.\.venv\Scripts\python.exe -m src.run_experiment data/raw/<snapshot_id>
```

ผลอยู่ใน `results/runs/<เวลา UTC>_<commit>/` โดยไม่เขียนทับรันเดิม

| ไฟล์ | เนื้อหา |
| --- | --- |
| `metadata.json` | config, seed, commit, เวอร์ชันแพ็กเกจ, SHA-256 ของข้อมูล, ค่าตั้งต้น และราคาหลัก |
| `convergence_runs.csv` | ราคาและช่วงความเชื่อมั่นของทุกรอบ |
| `convergence_summary.csv` | bias, SD, SE เฉลี่ย และ coverage ของแต่ละจำนวน path |
| `hypothesis_tests.csv` | ผลทดสอบทุกข้อ |
| `convergence.png` | กราฟสำหรับรายงาน |

ถ้า `dirty` ใน `metadata.json` เป็น `true` แปลว่ามีโค้ดที่ยังไม่ได้ commit ตอนรัน จึงอ้างอิงจาก commit อย่างเดียวไม่ได้

### Hypothesis

ใช้ระดับนัยสำคัญ 5% และปรับ p-value ของ H1 กับ H2 แยกกันด้วยวิธี Holm เพราะแต่ละข้อทดสอบกับ path หลายขนาด

- **H1 (หลัก)** ค่าเฉลี่ยของราคา Monte Carlo เท่ากับราคา Black–Scholes ใช้ z-test กับราคาที่ทำซ้ำ
- **H2** ช่วงความเชื่อมั่น 95% ครอบราคา Black–Scholes 95% ของรอบ ใช้ exact binomial test
- **H3** SD ของราคาลดตามรากที่สองของจำนวน path ความชันบนสเกล log-log จึงเป็น -0.5 ดูว่าช่วงความเชื่อมั่นของความชันครอบ -0.5 หรือไม่

การไม่ปฏิเสธสมมติฐานไม่ได้พิสูจน์ว่าสองวิธีเท่ากัน ให้ดูความกว้างของช่วงความเชื่อมั่นประกอบ

## หน้าที่ของไฟล์

| ไฟล์ | หน้าที่ |
| --- | --- |
| `src/config.py` | กำหนดและตรวจสอบค่าการทดลอง |
| `src/data_fetch.py` | ติดต่อแหล่งข้อมูลภายนอก |
| `src/data_io.py` | บันทึก CSV และ Metadata ตรวจความสมบูรณ์ และโหลด Snapshot จากเครื่อง |
| `src/data_validation.py` | ตรวจรูปแบบและคุณภาพของข้อมูล กันข้อมูลหลังวันประเมินมูลค่า และสรุปเป็นรายงาน |
| `src/features.py` | คำนวณ log return, σ รายปี และค่าตั้งต้นสำหรับตั้งราคา |
| `src/black_scholes.py` | หาราคา European call ด้วยสูตร Black–Scholes |
| `src/monte_carlo.py` | ประมาณราคา European call พร้อม standard error และช่วงความเชื่อมั่น |
| `src/convergence.py` | ประมาณราคาซ้ำหลายรอบในแต่ละจำนวน path แล้วสรุป |
| `src/statistical_tests.py` | ทดสอบ hypothesis ทั้งสามข้อและปรับ p-value ด้วยวิธี Holm |
| `src/plots.py` | วาดกราฟ convergence |
| `src/artifacts.py` | บันทึกผลแต่ละรันในโฟลเดอร์ใหม่พร้อมข้อมูลสำหรับทำซ้ำ |
| `src/run_experiment.py` | รันการทดลองทั้งหมดจาก Snapshot |

## วิธีทำงาน

เลือกพฤติกรรมเดียวและตกลงผลที่คาดหวังก่อนเขียนโค้ด

1. **Red** เขียนเทสต์แล้วรัน ตรวจว่าเทสต์ไม่ผ่านเพราะพฤติกรรมที่ต้องการยังขาดอยู่
2. **Green** เขียนโค้ดให้น้อยที่สุดที่ทำให้เทสต์ผ่าน แล้วรันซ้ำ
3. **Refactor** จัดโค้ดให้อ่านง่ายขึ้นโดยคงพฤติกรรมเดิม แล้วรันเทสต์ทั้งหมด

ใช้ `feat:` เมื่อเพิ่มความสามารถ `fix:` เมื่อแก้บั๊ก `test:` เมื่อเพิ่มเฉพาะเทสต์ และ `chore:` สำหรับการตั้งค่า
