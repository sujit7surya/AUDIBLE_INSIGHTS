import os
import pandas as pd
from .utils import assert_file, load_csv_strict, canonicalize_columns, save_json
from .schema import MERGE_KEYS

DATA_DIR = "data"
F1 = os.path.join(DATA_DIR, "Audible_Catlog.csv")
F2 = os.path.join(DATA_DIR, "Audible_Catlog_Advanced_Features.csv")
OUT_PARQUET = os.path.join(DATA_DIR, "books_merged.parquet")
META_PATH = os.path.join("models", "feature_columns.json")

def main():
    os.makedirs("models", exist_ok=True)

    assert_file(F1)
    assert_file(F2)

    d1 = load_csv_strict(F1)
    d2 = load_csv_strict(F2)

    d1 = canonicalize_columns(d1)
    d2 = canonicalize_columns(d2)

    # Drop exact duplicates early
    d1 = d1.drop_duplicates(subset=["title", "author"])
    d2 = d2.drop_duplicates(subset=["title", "author"])

    # Merge
    merged = pd.merge(d1, d2, on=["title", "author"], how="outer", suffixes=("", "_dup"))


    # If duplicate columns (rating, etc.) exist from both files, reconcile by preferring non-null
    for col in ["rating", "num_reviews", "price", "description", "genre", "listening_time"]:
        dup = f"{col}_dup"
        if dup in merged.columns:
            merged[col] = merged[col].combine_first(merged[dup])
            merged.drop(columns=[dup], inplace=True, errors="ignore")

    # Basic cleaning
    merged["rating"] = merged["rating"].fillna(0).clip(lower=0, upper=5)
    merged["num_reviews"] = merged["num_reviews"].fillna(0).clip(lower=0)
    merged["price"] = merged["price"].fillna(0).clip(lower=0)
    merged["description"] = merged["description"].fillna(merged["title"])
    merged["genre"] = merged["genre"].fillna("Unknown")

    # Keep only rows with titles and authors
    merged = merged[(merged["title"].str.len() > 0) & (merged["author"].str.len() > 0)]

    # Save
    merged.to_parquet(OUT_PARQUET, index=False)

    # Save the feature columns we rely on downstream (for app validation)
    save_json(
        {"columns": ["title","author","rating","num_reviews","price","description","genre"]},
        META_PATH
    )
    print(f"OK: wrote {OUT_PARQUET} with {len(merged)} rows")

if __name__ == "__main__":
    main()
