"""
AIFUL 24-Month Credit Default Prediction - core package.

  config    paths, column constants, model presets, training recipes
  data      loading, cleaning and validation of the competition CSVs
  features  feature engineering (unified, interactions, calendar, post-EDA groups)
  auxiliary Stage-1 twin auxiliary models on the 205k origination cohort
  models    k-fold x multi-seed trainers for LightGBM/DART, CatBoost, XGBoost
  nn        Tabular ResNet (PyTorch, CUDA)
  ensemble  rank blending, weight optimisation, Platt calibration
  io        run storage (runs/) and safe, traceable submission export (submissions/)
  pipeline  train / blend / tune workflows used by run.py
"""

import warnings

__version__ = "2.0.0"

# LightGBM >= 4.7 warns on every fit() that eval_set is deprecated; the API still works on 4.6 and 4.7.
warnings.filterwarnings('ignore', message=r".*'eval_set' is deprecated.*")
