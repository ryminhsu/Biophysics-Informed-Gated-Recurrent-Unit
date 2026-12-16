"""Shared by all models: data loading and windows, training loop and metrics, repeated runs."""
import os

import torch  # noqa: F401  loaded before xgboost / scikit-learn; on macOS their OpenMP runtimes clash otherwise

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'True')
os.environ.setdefault('OMP_NUM_THREADS', '1')
