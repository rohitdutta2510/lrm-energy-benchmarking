"""
Data preparation for BERT Token Predictor
==========================================
Reads math-baseline-tokens.csv, applies the log1p target transform,
splits into train / val, and writes:

    data/train.csv
    data/val.csv
    data/subject_enc.pkl   (LabelEncoder fitted on all subjects)

Run this once before training:
    python prepare_data.py
    python prepare_data.py --test_size 0.2   # override split ratio
"""

import os
import pickle
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_PATH  = "./math-baseline-tokens.csv"
DATA_DIR   = "./data"
TEST_SIZE  = 0.15
SEED       = 42
LOG_TARGET = True

os.makedirs(DATA_DIR, exist_ok=True)
np.random.seed(SEED)


def prepare(test_size: float = TEST_SIZE) -> None:
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows")
    print(df["total_tokens"].describe().to_string(), "\n")

    subject_enc = LabelEncoder().fit(df["subject"])
    n_subjects  = len(subject_enc.classes_)
    print(f"Subjects ({n_subjects}): {list(subject_enc.classes_)}")

    df["target"] = np.log1p(df["total_tokens"]) if LOG_TARGET else df["total_tokens"].astype(float)

    train_df, val_df = train_test_split(df, test_size=test_size, random_state=SEED)
    print(f"Split → train={len(train_df)}  val={len(val_df)}\n")

    for name, split in [("train", train_df), ("val", val_df)]:
        path = os.path.join(DATA_DIR, f"{name}.csv")
        split.to_csv(path, index=False)
        print(f"Saved {name} split ({len(split)} rows) → {path}")

    enc_path = os.path.join(DATA_DIR, "subject_enc.pkl")
    with open(enc_path, "wb") as f:
        pickle.dump(subject_enc, f)
    print(f"Saved subject encoder → {enc_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_size", type=float, default=TEST_SIZE,
                        help="Fraction of data to reserve for validation (default: 0.15)")
    args = parser.parse_args()
    prepare(test_size=args.test_size)
