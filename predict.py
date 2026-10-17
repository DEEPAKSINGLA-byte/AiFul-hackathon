#!/usr/bin/env python3
"""
==========================================================================================
STANDALONE INFERENCE ENGINE FOR AIFUL CREDIT DEFAULT PREDICTION
==========================================================================================
Usage:
    python predict.py <input_csv_path> [output_csv_path]

Example:
    python predict.py datasets/test.csv output_predictions.csv

In Python:
    from predict import predict_csv, predict_df
    preds_df = predict_csv("datasets/test.csv", "output.csv")
==========================================================================================
"""

import sys
import os
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import rankdata, norm
from scipy.optimize import root_scalar

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_TXT_PATH = os.path.join(BASE_DIR, 'models', 'champion_lightgbm.txt')
MODEL_PKL_PATH = os.path.join(BASE_DIR, 'models', 'champion_lightgbm.pkl')
CUST_CSV_PATH = os.path.join(BASE_DIR, 'datasets', 'customers.csv')

def load_model():
    """Loads the champion model weight file and required feature list."""
    if os.path.exists(MODEL_PKL_PATH):
        with open(MODEL_PKL_PATH, 'rb') as f:
            data = pickle.load(f)
            return data['model'], data['features']
    elif os.path.exists(MODEL_TXT_PATH):
        model = lgb.Booster(model_file=MODEL_TXT_PATH)
        return model, model.feature_name()
    else:
        raise FileNotFoundError(f"Model weight file not found at {MODEL_TXT_PATH} or {MODEL_PKL_PATH}")

def preprocess_and_engineer(df_raw):
    """Preprocesses input CSV data and extracts domain features."""
    df = df_raw.copy()
    
    # Merge customers.csv if ID is present and customer columns are missing
    if 'ID' in df.columns and 'Age (in months)' not in df.columns and os.path.exists(CUST_CSV_PATH):
        cust = pd.read_csv(CUST_CSV_PATH)
        overlap = ['Marital Status', 'Insurance Type', 'Company Size Category']
        cust2 = cust.rename(columns={c: 'app_' + c for c in overlap}).drop(columns=['12-Month Default Flag'], errors='ignore')
        df = df.merge(cust2, on='ID', how='left')

    # Safe column getter
    def get_col(c, default=0.0):
        return df[c].fillna(default) if c in df.columns else pd.Series(default, index=df.index)

    bal0 = get_col('Outstanding Loan Balance', 0.0)
    bal1 = get_col('Balance 1 Month Ago', 0.0)
    repay1 = get_col('Repayment Amount (Past 1 Month)', 0.0)
    repay2 = get_col('Repayment Amount (Past 2 Months)', 0.0)
    income = get_col('Total Annual Income', 0.0)

    # 1. Contractual 3% Minimum Payment Coverage
    exp1 = np.maximum(1000.0, bal0 * 0.03)
    exp2 = np.maximum(1000.0, bal1 * 0.03)
    df['repay_cov_m1'] = repay1 / (exp1 + 1.0)
    df['repay_cov_m2'] = repay2 / (exp2 + 1.0)
    df['repay_shortfall'] = np.maximum(0.0, exp1 - repay1)

    # 2. Frozen Balance Delinquency
    dB0 = bal0 - bal1
    df['flat_streak'] = ((dB0 == 0) & (bal1 > 0)).astype(int)
    df['frozen_delinquent'] = ((df['flat_streak'] == 1) & (repay1 == 0) & (bal0 > 0)).astype(int)

    # 3. Statutory Debt Ceiling Distance (¥100k, ¥300k, ¥500k, ¥1M, ¥1.5M)
    thresholds = np.array([100000.0, 300000.0, 500000.0, 1000000.0, 1500000.0])
    b_vals = bal0.values
    df['dist_to_statutory_cap'] = np.min(np.abs(b_vals[:, None] - thresholds[None, :]), axis=1)
    df['is_exact_statutory_cap'] = (df['dist_to_statutory_cap'] < 100.0).astype(int)

    # 4. Round Payments & Financial Ratios
    df['is_round_1k'] = ((repay1 > 0) & (repay1 % 1000 == 0)).astype(int)
    df['bal_to_income'] = bal0 / (income + 1.0)
    
    return df

def calibrate_predictions(raw_p, target_mean=0.08271):
    """Calibrates predictions to the target base rate using probit quantile scaling."""
    ranked = rankdata(raw_p) / len(raw_p)
    ranked = np.clip(ranked, 1e-5, 1 - 1e-5)
    z = norm.ppf(ranked)
    
    def f(d):
        return np.mean(1 / (1 + np.exp(-(z + d)))) - target_mean
        
    try:
        sol = root_scalar(f, bracket=[-5, 5], method='brentq')
        cal = 1 / (1 + np.exp(-(z + sol.root)))
    except Exception:
        cal = raw_p * (target_mean / np.mean(raw_p))
        
    return np.clip(cal, 0.005, 0.95)

def predict_df(df_input):
    """Takes a pandas DataFrame and returns a DataFrame with ID and predictions."""
    model, feature_cols = load_model()
    df_fe = preprocess_and_engineer(df_input)
    
    # Ensure all required features exist, filling missing with 0
    X = pd.DataFrame(index=df_fe.index)
    for c in feature_cols:
        if c in df_fe.columns and df_fe[c].dtype in [int, float, 'int64', 'float64']:
            X[c] = df_fe[c].fillna(0)
        else:
            X[c] = 0.0

    raw_preds = model.predict(X)
    cal_preds = calibrate_predictions(raw_preds)
    
    if 'ID' in df_input.columns:
        result = pd.DataFrame({
            'ID': df_input['ID'].astype(int),
            '24-Month Default Flag': cal_preds
        })
    else:
        result = pd.DataFrame({
            '24-Month Default Flag': cal_preds
        })
    return result

def predict_csv(input_path, output_path=None):
    """Reads input CSV, predicts default probability, and saves to output CSV."""
    print(f"Loading input data from: {input_path}")
    df_in = pd.read_csv(input_path)
    print(f"  Rows loaded: {len(df_in):,}")
    
    print("Running inference with champion model weights...")
    df_out = predict_df(df_in)
    
    if output_path is not None:
        df_out.to_csv(output_path, index=False)
        print(f"✓ Predictions successfully saved to: {output_path}")
        print(f"  Mean Default Risk: {df_out['24-Month Default Flag'].mean():.5f}")
        print(f"  Min: {df_out['24-Month Default Flag'].min():.5f} | Max: {df_out['24-Month Default Flag'].max():.5f}")
    
    return df_out

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python predict.py <input_csv_path> [output_csv_path]")
        print("Example: python predict.py datasets/test.csv output_predictions.csv")
        sys.exit(1)
        
    in_file = sys.argv[1]
    out_file = sys.argv[2] if len(sys.argv) > 2 else "predictions.csv"
    predict_csv(in_file, out_file)
