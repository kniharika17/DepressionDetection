"""
generate_splits.py — Central Data Registry for the Capstone Pipeline

This script creates ONE authoritative train/val/test split from the cleaned dataset.
All training phases (Phase 1, 2, 3, and Final Eval) must use these exact files.

Split Strategy:
  - Train: 70% — for model training 
  - Val:   10% — for hyperparameter tuning 
  - Test:  20% — for final blind evaluation 

All splits are STRATIFIED to preserve class balance.
"""

import pandas as pd
import json
from sklearn.model_selection import train_test_split
import os
from datetime import datetime

RANDOM_STATE = 42  # locked seed for reproducibility


def main():
    print("📥 Loading Cleaned Dataset...")
    # Handle pathing if run from primary_dataset_PP or root
    csv_name = "Mental-Health-Twitter-Cleaned.csv"
    if not os.path.exists(csv_name):
        csv_name = os.path.join("..", csv_name)

    df = pd.read_csv(csv_name)

    # Clean up
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)

    total_before_dedup = len(df)

    # -------------------------------------------------------
    # FIX 3: Remove duplicate tweets BEFORE splitting
    # -------------------------------------------------------
    df = df.drop_duplicates(subset=['post_text'], keep='first')
    dupes_removed = total_before_dedup - len(df)
    if dupes_removed > 0:
        print(f"⚠️  Removed {dupes_removed} duplicate tweets")

    # -------------------------------------------------------
    # FIX 1: Add explicit unique ID column
    # -------------------------------------------------------
    df = df.reset_index(drop=True)
    df['row_id'] = range(len(df))

    total = len(df)
    print(f"📊 Total: {total}")

    # STEP 1: Split off 20% Test
    df_trainval, df_test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_STATE, stratify=df['label']
    )

    # STEP 2: Split remaining 80% into 70% Train + 10% Val
    df_train, df_val = train_test_split(
        df_trainval, test_size=0.125, random_state=RANDOM_STATE, stratify=df_trainval['label']
    )

    # OVERLAP CHECK
    train_ids = set(df_train['row_id'])
    val_ids = set(df_val['row_id'])
    test_ids = set(df_test['row_id'])

    assert len(train_ids & val_ids) == 0, "LEAK: Train/Val overlap!"
    assert len(train_ids & test_ids) == 0, "LEAK: Train/Test overlap!"
    assert len(val_ids & test_ids) == 0, "LEAK: Val/Test overlap!"

    # Text overlap verification
    train_texts = set(df_train['post_text'].values)
    val_texts = set(df_val['post_text'].values)
    test_texts = set(df_test['post_text'].values)
    text_leak_tv = len(train_texts & val_texts)
    text_leak_tt = len(train_texts & test_texts)
    text_leak_vt = len(val_texts & test_texts)

    # -------------------------------------------------------
    # SAVE SPLITS
    # -------------------------------------------------------
    # Save to the parent Dataset/ directory
    base_dir = os.path.dirname(csv_name)
    df_train.drop(columns=['row_id']).to_csv(os.path.join(base_dir, "train.csv"), index=False)
    df_val.drop(columns=['row_id']).to_csv(os.path.join(base_dir, "val.csv"), index=False)
    df_test.drop(columns=['row_id']).to_csv(os.path.join(base_dir, "test.csv"), index=False)

    print(f"\n📋 SPLIT REPORT")
    for name, split_df in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        print(f"  {name}: {len(split_df)} rows")

    # -------------------------------------------------------
    # SAVE CONFIG (Exact keys as requested)
    # -------------------------------------------------------
    split_config = {
        "random_state": RANDOM_STATE,
        "train_pct": 70,
        "val_pct": 10,
        "test_pct": 20,
        "stratified": True,
        "stratify_column": "label",
        "source_file": "Mental-Health-Twitter-Cleaned.csv",
        "duplicates_removed": dupes_removed,
        "total_rows_after_dedup": total,
        "train_rows": len(df_train),
        "val_rows": len(df_val),
        "test_rows": len(df_test),
        "generated_at": datetime.now().isoformat(),
        "text_overlap_train_val": text_leak_tv,
        "text_overlap_train_test": text_leak_tt,
        "text_overlap_val_test": text_leak_vt,
    }

    with open(os.path.join(base_dir, "split_config.json"), "w") as f:
        json.dump(split_config, f, indent=2)

    print(f"\n✅ Definitive Splits Restored in {base_dir}/")

if __name__ == '__main__':
    main()
