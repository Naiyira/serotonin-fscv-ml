"""Shared utilities for FSCV classification."""

import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_curve, f1_score, roc_auc_score, precision_score, recall_score, confusion_matrix

RANDOM_STATE = 42
BALANCE_RATIO = 3 # change to adjust class balance

def load_features():
    """Load engineered features from features.csv."""
    print("Loading engineered features...")
    df = pd.read_csv("features.csv")
    feat_cols = [c for c in df.columns if c not in ['window_id', 'label', 'group_id']]
    X = df[feat_cols].values.astype(np.float32)
    y, groups = df['label'].values, df['group_id'].astype(str).values
    print(f" {len(y)} windows, {len(feat_cols)} features")
    return X, y, groups

def load_raw_for_features():
    """Load raw data in same order as features.csv."""
    print("Loading raw data (matching features.csv order)...")
    df = pd.read_csv("features.csv")
    X = np.array([np.load(f"window_arrays/{wid}.npy").flatten() for wid in df['window_id']], dtype=np.float32)
    y, groups = df['label'].values, df['group_id'].astype(str).values
    print(f" {len(y)} windows, 22000 features")
    return X, y, groups

def find_threshold(y_true, y_proba):
    """Find threshold maximizing F1."""
    prec, rec, thresh = precision_recall_curve(y_true, y_proba)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-8)
    return thresh[np.argmax(f1)]

def compute_metrics(y_true, y_proba):
    """Compute classification metrics."""
    thresh = find_threshold(y_true, y_proba)
    y_pred = (y_proba >= thresh).astype(int)
    return {
        'threshold': float(thresh),
        'precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, zero_division=0)),
        'auc': float(roc_auc_score(y_true, y_proba)),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
    }

def print_metrics(m, name):
    """Display metrics."""
    cm = m['confusion_matrix']
    print(f"\n{name} RESULTS")
    print(f" Threshold: {m['threshold']:.4f} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f}")
    print(f" F1: {m['f1']:.4f} | AUC: {m['auc']:.4f}")
    print(f" Confusion: TN={cm[0][0]} FP={cm[0][1]} | FN={cm[1][0]} TP={cm[1][1]}")

def select_models(action="train"):
    """Interactive model selection."""
    print(f"\nSelect models to {action}: 1=RF 2=XGB 3=MLP 4=ALL 0=Exit")
    choice = input("Choice: ").strip()
    if choice == '0': return []
    if choice == '4': return ['rf', 'xgb', 'mlp']
    return [{'1': 'rf', '2': 'xgb', '3': 'mlp'}.get(c) for c in choice if c in '123']
