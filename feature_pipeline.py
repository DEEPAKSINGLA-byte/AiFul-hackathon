#!/usr/bin/env python3
"""
==========================================================================================
AIFUL CREDIT DEFAULT: 73-FEATURE EXTRACTION PIPELINE FOR WEB / BACKEND INTEGRATION
==========================================================================================
Give this file to your teammate for the website backend.

Quick Example for Teammate:
----------------------------
from feature_pipeline import prepare_73_features
import lightgbm as lgb
import pandas as pd

# 1. Load the model weights
model = lgb.Booster(model_file="models/champion_lightgbm.txt")

# 2. Extract features from incoming form/CSV data
df_raw = pd.read_csv("incoming_customer_data.csv")
X = prepare_73_features(df_raw, customers_csv_path="datasets/customers.csv")

# 3. Predict default probability
default_prob = model.predict(X)
==========================================================================================
"""

import os
import numpy as np
import pandas as pd

# The exact 73 features expected by models/champion_lightgbm.txt
EXPECTED_73_FEATURES = [
    'Marital_Status', 'Insurance_Type', 'Company_Size_Category', 'Work_Experience_(months)', 
    'Income_Proof_Submitted', 'Total_Annual_Income', 'Auto-Debit_Flag', 'Number_of_Loan_Settlements', 
    'Outstanding_Loan_Balance', 'Balance_1_Month_Ago', 'Balance_2_Months_Ago', 'Balance_3_Months_Ago', 
    'Balance_4_Months_Ago', 'Balance_5_Months_Ago', 'Balance_6_Months_Ago', 
    'Additional_Borrowing_Amount_(Past_1_Month)', 'Additional_Borrowing_Amount_(Past_2_Months)', 
    'Additional_Borrowing_Amount_(Past_3_Months)', 'Additional_Borrowing_Amount_(Past_4_Months)', 
    'Additional_Borrowing_Amount_(Past_5_Months)', 'Additional_Borrowing_Amount_(Past_6_Months)', 
    'Additional_Borrowing_Count_(Past_1_Month)', 'Additional_Borrowing_Count_(Past_2_Months)', 
    'Additional_Borrowing_Count_(Past_3_Months)', 'Additional_Borrowing_Count_(Past_4_Months)', 
    'Additional_Borrowing_Count_(Past_5_Months)', 'Additional_Borrowing_Count_(Past_6_Months)', 
    'Repayment_Amount_(Past_1_Month)', 'Repayment_Amount_(Past_2_Months)', 
    'Repayment_Amount_(Past_3_Months)', 'Repayment_Amount_(Past_4_Months)', 
    'Repayment_Amount_(Past_5_Months)', 'Repayment_Amount_(Past_6_Months)', 
    'Repayment_Count_(Past_1_Month)', 'Repayment_Count_(Past_2_Months)', 
    'Repayment_Count_(Past_3_Months)', 'Repayment_Count_(Past_4_Months)', 
    'Repayment_Count_(Past_5_Months)', 'Repayment_Count_(Past_6_Months)', 
    'Application_Channel', 'Gender', 'app_Marital_Status', 'Age_(in_months)', 
    'Residence_Period_(in_months)', 'Occupation_Category', 'Industry_Category', 
    'Employment_Type_Category', 'app_Insurance_Type', 'app_Company_Size_Category', 
    'Business_Entity_Type', 'Declared_Annual_Income', 'Payday', 
    'Declared_Number_of_Borrowings', 'Declared_Borrowing_Amount', 'Desired_Credit_Limit', 
    'Residence_Type', 'Rent_Burden', 'Residence_Ownership_Status', 'Number_of_Dependents', 
    'Number_of_Dependent_Children', 'Home_Phone_Number_Available', 
    'Mobile_Phone_Number_Available', 'Employer_Phone_Number_Available', 
    'Driver_Licence_Number_Available', 'repay_cov_m1', 'repay_cov_m2', 'repay_shortfall', 
    'flat_streak', 'frozen_delinquent', 'dist_to_statutory_cap', 'is_exact_statutory_cap', 
    'is_round_1k', 'bal_to_income'
]

def prepare_73_features(df_input, customers_csv_path=None):
    """
    Transforms any raw input DataFrame into the exact 73 numerical features
    required by the Champion LightGBM model.
    
    Parameters:
    -----------
    df_input : pd.DataFrame
        Input table containing borrower loan information (e.g., from test.csv, web form, or API payload).
    customers_csv_path : str, optional
        Path to datasets/customers.csv. If provided and ID is in df_input, merges demographic fields.
        
    Returns:
    --------
    pd.DataFrame
        A DataFrame with exactly 73 columns matching the champion model weights.
    """
    df = df_input.copy()
    
    # 1. Merge customer demographics if customers.csv is provided
    if customers_csv_path and os.path.exists(customers_csv_path) and 'ID' in df.columns:
        if 'Age (in months)' not in df.columns:
            cust = pd.read_csv(customers_csv_path)
            overlap = ['Marital Status', 'Insurance Type', 'Company Size Category']
            cust2 = cust.rename(columns={c: 'app_' + c for c in overlap}).drop(columns=['12-Month Default Flag'], errors='ignore')
            df = df.merge(cust2, on='ID', how='left')

    # Helper for robust column retrieval with fallback
    def col(name, default=0.0):
        if name in df.columns:
            return df[name].fillna(default)
        alt = name.replace('_', ' ')
        if alt in df.columns:
            return df[alt].fillna(default)
        return pd.Series(default, index=df.index)

    bal0 = col('Outstanding Loan Balance')
    bal1 = col('Balance 1 Month Ago')
    repay1 = col('Repayment Amount (Past 1 Month)')
    repay2 = col('Repayment Amount (Past 2 Months)')
    income = col('Total Annual Income')

    # 2. Compute the 9 Reduced Domain Features
    # Contractual 3% minimum monthly installment
    exp1 = np.maximum(1000.0, bal0 * 0.03)
    exp2 = np.maximum(1000.0, bal1 * 0.03)
    df['repay_cov_m1'] = repay1 / (exp1 + 1.0)
    df['repay_cov_m2'] = repay2 / (exp2 + 1.0)
    df['repay_shortfall'] = np.maximum(0.0, exp1 - repay1)

    # Consecutive flat balance & delinquency freeze
    dB0 = bal0 - bal1
    df['flat_streak'] = ((dB0 == 0) & (bal1 > 0)).astype(int)
    df['frozen_delinquent'] = ((df['flat_streak'] == 1) & (repay1 == 0) & (bal0 > 0)).astype(int)

    # Japanese statutory credit ceiling distance (¥100k, ¥300k, ¥500k, ¥1M, ¥1.5M)
    caps = np.array([100000.0, 300000.0, 500000.0, 1000000.0, 1500000.0])
    b_vals = bal0.values
    df['dist_to_statutory_cap'] = np.min(np.abs(b_vals[:, None] - caps[None, :]), axis=1)
    df['is_exact_statutory_cap'] = (df['dist_to_statutory_cap'] < 100.0).astype(int)

    # Repayment round ¥1,000 modulus flag
    df['is_round_1k'] = ((repay1 > 0) & (repay1 % 1000 == 0)).astype(int)
    # Debt to annual income ratio
    df['bal_to_income'] = bal0 / (income + 1.0)

    # 3. Assemble and align the exact 73 columns
    X = pd.DataFrame(index=df.index)
    for feat in EXPECTED_73_FEATURES:
        if feat in df.columns:
            X[feat] = pd.to_numeric(df[feat], errors='coerce').fillna(0.0)
        else:
            raw_name = feat.replace('_', ' ')
            if raw_name in df.columns:
                X[feat] = pd.to_numeric(df[raw_name], errors='coerce').fillna(0.0)
            else:
                X[feat] = 0.0

    return X

if __name__ == '__main__':
    print("Testing feature_pipeline.py on datasets/test.csv...")
    sample_df = pd.read_csv('datasets/test.csv', nrows=5)
    X_test = prepare_73_features(sample_df, customers_csv_path='datasets/customers.csv')
    print(f"✓ Successfully generated feature matrix of shape: {X_test.shape}")
    print(f"✓ Columns generated: {len(X_test.columns)} (Matches EXPECTED_73_FEATURES: {list(X_test.columns) == EXPECTED_73_FEATURES})")
