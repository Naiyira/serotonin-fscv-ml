"""
Test trained models on (run train_models.py before this).
Usage: python test_models.py [all|rf|xgb|mlp]
"""

import os, sys, json, pickle, numpy as np, pandas as pd
from utils import compute_metrics, print_metrics, RANDOM_STATE
from scipy.stats import skew, kurtosis
from scipy.special import expit
import torch, torch.nn as nn

os.makedirs("results", exist_ok=True)

def extract_features(arr):
    """Extract 12 features from raw window as numpy array."""
    V_START, V_END = 200, 400
    sero = arr[V_START:V_END, :]
    flat = arr.flatten()
    return np.array([
        sero.max(),
        sero.mean(axis=1).argmax() + V_START,
        (sero.mean(axis=1) > sero.mean(axis=1).max() * 0.5).sum(),
        sero.min(),
        np.abs(sero).sum(),
        np.abs(arr).sum(),
        flat.mean(),
        flat.std(),
        skew(flat),
        kurtosis(flat),
        arr.mean(axis=0)[-5:].mean() - arr.mean(axis=0)[:5].mean(),
        arr.mean(axis=0).argmax(),
    ])

def test_rf(X, y):
    path = "models/rf_model.pkl"
    if not os.path.exists(path): return None
    data = pickle.load(open(path, 'rb'))
    proba = data['model'].predict_proba(X)[:, 1]
    metrics = compute_metrics(y, proba)
    print_metrics(metrics, 'RF')
    json.dump(metrics, open("results/rf_test.json", 'w'), default=float)
    np.save("results/rf_proba.npy", proba)
    return metrics

def test_xgb(X, y):
    path = "models/xgb_model.pkl"
    if not os.path.exists(path): return None
    data = pickle.load(open(path, 'rb'))
    proba = data['model'].predict_proba(X)[:, 1]
    metrics = compute_metrics(y, proba)
    print_metrics(metrics, 'XGB')
    json.dump(metrics, open("results/xgb_test.json", 'w'), default=float)
    np.save("results/xgb_proba.npy", proba)
    return metrics

def test_mlp(X, y):
    path = "models/mlp_model.pkl"
    if not os.path.exists(path): return None
    
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(22000, 256), nn.ReLU(), nn.Dropout(0.3),
                                     nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 1))
        def forward(self, x): return self.net(x)
    
    data = pickle.load(open(path, 'rb'))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MLP().to(device)
    model.load_state_dict(data['model_state']); model.eval()
    
    X_norm = (X - data['mean']) / (data['std'] + 1e-8)
    with torch.no_grad():
        logits = model(torch.FloatTensor(X_norm).to(device)).cpu().numpy().flatten()
        proba = expit(logits)
    
    metrics = compute_metrics(y, proba)
    print_metrics(metrics, 'MLP')
    json.dump(metrics, open("results/mlp_test.json", 'w'), default=float)
    np.save("results/mlp_proba.npy", proba)
    return metrics

def main(selected=None):
    """Test selected models."""
    if selected is None:
        selected = ['rf', 'xgb', 'mlp']
    
    # Load TEST set (held out during feature extraction)
    print("\nLoading TEST set...")
    test_meta = pd.read_csv("windows_metadata_test.csv")
    y_test = test_meta['label'].values
    
    print(f"Test set: {len(y_test)} samples ({(y_test==1).sum()} serotonin, {(y_test==0).sum()} nothing)")
    
    # Extract features from TEST windows
    print("Extracting features from test windows...")
    X_feat_test = np.array([extract_features(np.load(f"window_arrays/{wid}.npy"))
                            for wid in test_meta['window_id'].values])
    
    # Also load raw test windows for MLP
    X_raw_test = np.array([np.load(f"window_arrays/{wid}.npy").flatten() 
                           for wid in test_meta['window_id'].values])
    
    print(f"Features extracted: {X_feat_test.shape}\n")
    
    results = {}
    
    if 'rf' in selected:
        results['rf'] = test_rf(X_feat_test, y_test)
    if 'xgb' in selected:
        results['xgb'] = test_xgb(X_feat_test, y_test)
    if 'mlp' in selected:
        results['mlp'] = test_mlp(X_raw_test, y_test)
    
    # Summary
    print("\n" + "="*40)
    for name, metrics in results.items():
        if metrics:
            print(f"{name.upper()}: F1={metrics['f1']:.4f}, AUC={metrics['auc']:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()