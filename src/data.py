"""
Data loading, cleaning, validation, and memory downcasting.
"""

import os
import time
import numpy as np
import pandas as pd

def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcasts float64 to float32 and int64 to int32 for high CPU cache efficiency."""
    for col in df.columns:
        col_type = df[col].dtype
        if col_type == 'float64':
            df[col] = df[col].astype(np.float32)
        elif col_type == 'int64' and col != 'ID':
            df[col] = df[col].astype(np.int32)
    return df

def load_and_clean_data(data_dir: str = 'datasets', verbose: bool = True):
    """
    Loads customers.csv, train.csv, and test.csv.
    Performs data integrity checks:
      - Drops 3 trailing empty rows from train.csv (indices 93987-93989).
      - Asserts 0 duplicate IDs across all files.
      - Asserts 100% ID coverage in customers.csv and 0 train/test overlap.
      - Verifies survivorship invariant (12M Default Flag == 0 for all train/test rows).
      - Downcasts float64 -> float32 and int64 -> int32.
    """
    t0 = time.time()
    cust_path = os.path.join(data_dir, 'customers.csv')
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')

    cust = pd.read_csv(cust_path)
    train_raw = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    # Sanitize: Drop 3 trailing null rows from train.csv
    n_raw_train = len(train_raw)
    train = train_raw.dropna(subset=['ID']).copy()
    train['ID'] = train['ID'].astype(int)
    test['ID'] = test['ID'].astype(int)
    cust['ID'] = cust['ID'].astype(int)

    # Integrity Assertions
    assert cust['ID'].duplicated().sum() == 0, "Duplicate IDs found in customers.csv!"
    assert train['ID'].duplicated().sum() == 0, "Duplicate IDs found in train.csv!"
    assert test['ID'].duplicated().sum() == 0, "Duplicate IDs found in test.csv!"

    train_ids = set(train['ID'])
    test_ids = set(test['ID'])
    cust_ids = set(cust['ID'])

    assert train_ids.issubset(cust_ids), "Train IDs missing from customers.csv!"
    assert test_ids.issubset(cust_ids), "Test IDs missing from customers.csv!"
    assert len(train_ids.intersection(test_ids)) == 0, "Train and Test IDs overlap!"

    # Survivorship Invariant: All train and test borrowers survived Month 12
    train_12m = cust[cust['ID'].isin(train_ids)]['12-Month Default Flag']
    test_12m = cust[cust['ID'].isin(test_ids)]['12-Month Default Flag']
    assert (train_12m == 0).all(), "Survivorship violation: train borrower defaulted at Month 12!"
    assert (test_12m == 0).all(), "Survivorship violation: test borrower defaulted at Month 12!"

    # Downcast memory
    cust = downcast_dtypes(cust)
    train = downcast_dtypes(train)
    test = downcast_dtypes(test)

    if verbose:
        print(f"✓ Data loaded & validated in {time.time() - t0:.2f}s:")
        print(f"  - customers: {cust.shape} (205k originations)")
        print(f"  - train:     {train.shape} (dropped {n_raw_train - len(train)} nulls, 93,987 clean rows)")
        print(f"  - test:      {test.shape} (31,330 prediction rows)")

    return cust, train, test
