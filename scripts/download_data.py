"""Fetch a new snapshot without changing the reference dataset."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import yfinance as yf

START, END = "2024-01-01", "2026-01-01"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"
DATA = Path(__file__).resolve().parents[1] / "data"


def download():
    stock = yf.Ticker("BRK-B").history(
        start=START, end=END, auto_adjust=False, actions=True, keepna=True
    )
    stock.index = stock.index.tz_localize(None)  # Preserve New York trading dates.
    rates = pd.read_csv(FRED, index_col=0, parse_dates=True, na_values=["."])
    rates = rates.loc[(rates.index >= START) & (rates.index < END)]
    return {"BRK-B_2024_2025.csv": stock, "DGS3MO.csv": rates}


if __name__ == "__main__":
    tables = download()
    stamp = datetime.now(timezone.utc)
    folder = DATA / "refresh" / stamp.strftime("%Y%m%dT%H%M%SZ")
    meta = dict(retrieved_utc=stamp.isoformat(), start=START, end_exclusive=END,
                stock="https://finance.yahoo.com/quote/BRK-B/history/",
                stock_unit="USD", fred=FRED, rate_unit="percent per year", files={})
    for name, table in tables.items():
        if len(table) < 490 or str(table.index[-1].date()) != "2025-12-31":
            raise ValueError(f"Check date coverage for {name}")
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        table.to_csv(path, index_label="Date", lineterminator="\n")
        meta["files"][name] = dict(rows=len(table), sha256=sha256(path.read_bytes()).hexdigest())
        print(name, len(table), table.tail(1).to_string())
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    print(folder)
