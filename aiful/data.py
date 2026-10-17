"""
Data loading, cleaning, validation and memory downcasting.
"""

import time
import numpy as np
import pandas as pd

from .config import DATA_DIR, OVERLAP_COLS, TARGET


def downcast_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcasts float64 -> float32 and int64 -> int32 (except ID) for CPU cache efficiency."""
    for col in df.columns:
        if df[col].dtype == 'float64':
            df[col] = df[col].astype(np.float32)
        elif df[col].dtype == 'int64' and col != 'ID':
            df[col] = df[col].astype(np.int32)
    return df


def load_and_clean_data(data_dir=DATA_DIR, verbose: bool = True):
    """
    Loads customers.csv, train.csv and test.csv and enforces the dataset invariants:
      - drops the blank trailing rows some copies of train.csv contain (missing ID),
      - no duplicate IDs, every train/test ID present in customers.csv, train/test disjoint,
      - survivorship: 12-Month Default Flag == 0 for every train/test borrower.
    Returns (cust, train, test).
    """
    t0 = time.time()
    data_dir = str(data_dir)
    cust = pd.read_csv(f'{data_dir}/customers.csv')
    train_raw = pd.read_csv(f'{data_dir}/train.csv')
    test = pd.read_csv(f'{data_dir}/test.csv')

    train = train_raw.dropna(subset=['ID']).copy()
    for df in (train, test, cust):
        df['ID'] = df['ID'].astype(int)

    for name, df in (('customers', cust), ('train', train), ('test', test)):
        assert df['ID'].duplicated().sum() == 0, f"Duplicate IDs found in {name}.csv!"

    train_ids, test_ids, cust_ids = set(train['ID']), set(test['ID']), set(cust['ID'])
    assert train_ids <= cust_ids, "Train IDs missing from customers.csv!"
    assert test_ids <= cust_ids, "Test IDs missing from customers.csv!"
    assert not (train_ids & test_ids), "Train and Test IDs overlap!"

    flag_12m = cust.set_index('ID')['12-Month Default Flag']
    assert (flag_12m.loc[list(train_ids)] == 0).all(), "Survivorship violation in train!"
    assert (flag_12m.loc[list(test_ids)] == 0).all(), "Survivorship violation in test!"

    cust, train, test = downcast_dtypes(cust), downcast_dtypes(train), downcast_dtypes(test)

    if verbose:
        print(f"✓ Data loaded & validated in {time.time() - t0:.1f}s | customers {cust.shape} | "
              f"train {train.shape} (dropped {len(train_raw) - len(train)} blank rows) | test {test.shape}")
    return cust, train, test


def merge_customers(snapshot: pd.DataFrame, cust: pd.DataFrame, aux_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Joins a month-12 snapshot (train or test) with application data from customers.csv.
    The three overlapping application columns are prefixed 'app_' so t=0 and t=12 values coexist;
    the 12-Month Default Flag is dropped (constant 0 in the modelling population).
    """
    cust_prefixed = (cust.rename(columns={c: 'app_' + c for c in OVERLAP_COLS})
                         .drop(columns=['12-Month Default Flag'], errors='ignore'))
    d = snapshot.merge(cust_prefixed, on='ID', how='left')
    if aux_df is not None:
        d = d.merge(aux_df, on='ID', how='left')
    return d


def target(train: pd.DataFrame) -> np.ndarray:
    return train[TARGET].astype(int).values
