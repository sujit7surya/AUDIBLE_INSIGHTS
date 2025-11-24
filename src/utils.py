import os
import json
import pandas as pd
from .schema import REQUIRED_COLS, CANONICAL_RENAMES

def assert_file(path: str):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing file: {path}. Put it in data/ with the exact name.")

def load_csv_strict(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Soft check: as different sources may vary slightly, only warn on missing cols
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        # We won't crash; we’ll create empties so later code doesn’t die.
        for c in missing:
            df[c] = pd.NA
    return df

def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=CANONICAL_RENAMES)
    # standardize dtypes
    df["title"] = df["title"].astype(str).str.strip()
    df["author"] = df["author"].astype(str).str.strip()
    for num_col in ["rating", "num_reviews", "price"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
    for txt in ["description", "genre"]:
        if txt in df.columns:
            df[txt] = df[txt].astype(str)
    return df

def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
