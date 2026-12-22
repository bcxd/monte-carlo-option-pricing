"""Offline checks on the reference snapshot."""
from hashlib import sha256
import json
from pathlib import Path
import pandas as pd

data = Path(__file__).resolve().parents[1] / "data"
meta = json.loads((data / "metadata.json").read_text())
for name, info in meta["files"].items():
    path = data / "raw" / name
    if sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError(f"File changed: {name}")
    df = pd.read_csv(path, index_col="Date", parse_dates=True)
    dates = df.index
    if not (len(df) == info["rows"] and dates.is_unique and dates.is_monotonic_increasing
            and dates.min() >= pd.Timestamp(meta["start"]) and dates.max() < pd.Timestamp(meta["end_exclusive"])):
        raise ValueError(f"Check dates: {name}")
    print(name, len(df), dates.min().date(), dates.max().date())
    print("Missing:", df.isna().sum().to_dict())
    if "Close" in df:
        if not df[["Close", "Adj Close"]].gt(0).all().all():
            raise ValueError("Missing or invalid price")
        print("Last close USD", round(df.Close.iloc[-1], 2))
    else:
        series = df["DGS3MO"].dropna()
        print("Reported yields", len(series), "Last", series.index[-1].date(), series.iloc[-1], "%")
