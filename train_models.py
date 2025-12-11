"""
Train RF, XGBoost, and/or MLP
Usage: python train_models.py [all|rf|xgb|mlp]
"""

import os, sys, pickle, numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import xgboost as xgb
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from utils import load_features, load_raw_for_features, compute_metrics, print_metrics, select_models, RANDOM_STATE
from scipy.special import expit


def main(selected=None):
    """Train selected models (RF, XGB, MLP)."""
    if selected is None:
        selected = ['rf', 'xgb', 'mlp']
    
    args = [a.lower() for a in sys.argv[1:]]
    selected = select_models("train") if not args else ['rf', 'xgb', 'mlp'] if 'all' in args else [a for a in args if a in ['rf', 'xgb', 'mlp']]
    
    if not selected: print("No models selected."); exit()
    if not os.path.exists("features.csv"): print("features.csv not found. Run extract_features.py first"); exit()
    
    X_feat, y, groups = load_features()
    X_raw, _, _ = load_raw_for_features()
    
    results = {}
    if 'rf' in selected: results['rf'] = train_rf(X_feat, y, groups)
    if 'xgb' in selected: results['xgb'] = train_xgb(X_feat, y, groups)
    if 'mlp' in selected: results['mlp'] = train_mlp(X_raw, y, groups)
    
    print("\n" + "="*40 + "\nSUMMARY\n" + "="*40)
    for n, m in results.items(): print(f" {n.upper()}: F1={m['f1']:.4f} AUC={m['auc']:.4f}")


os.makedirs("models", exist_ok=True)
N_SPLITS = 5

def train_rf(X, y, groups):
    """Train Random Forest with GroupKFold."""
    print("\nTraining Random Forest...")
    gkf, y_true_all, y_proba_all = GroupKFold(N_SPLITS), [], []
    
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        clf = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
        clf.fit(X[tr], y[tr])
        y_true_all.extend(y[te]); y_proba_all.extend(clf.predict_proba(X[te])[:, 1])
        print(f" Fold {fold+1}/{N_SPLITS}")
    
    metrics = compute_metrics(np.array(y_true_all), np.array(y_proba_all))
    print_metrics(metrics, "RF")
    
    final = RandomForestClassifier(n_estimators=200, max_depth=20, class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE)
    final.fit(X, y)
    pickle.dump({'model': final, 'threshold': metrics['threshold']}, open("models/rf_model.pkl", 'wb'))
    return metrics

def train_xgb(X, y, groups):
    """Train XGBoost with GroupKFold."""
    print("\nTraining XGBoost...")
    gkf, y_true_all, y_proba_all = GroupKFold(N_SPLITS), [], []
    scale = (y == 0).sum() / (y == 1).sum()
    
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, scale_pos_weight=scale, random_state=RANDOM_STATE, verbosity=0)
        clf.fit(X[tr], y[tr])
        y_true_all.extend(y[te]); y_proba_all.extend(clf.predict_proba(X[te])[:, 1])
        print(f" Fold {fold+1}/{N_SPLITS}")
    
    metrics = compute_metrics(np.array(y_true_all), np.array(y_proba_all))
    print_metrics(metrics, "XGB")
    
    final = xgb.XGBClassifier(n_estimators=200, max_depth=6, scale_pos_weight=scale, random_state=RANDOM_STATE, verbosity=0)
    final.fit(X, y)
    pickle.dump({'model': final, 'threshold': metrics['threshold']}, open("models/xgb_model.pkl", 'wb'))
    return metrics

def train_mlp(X, y, groups):
    """Train MLP with GroupKFold CV. No balancing - uses FocalLoss."""
    print("\nTraining MLP (raw 22,000 features, no pre-balancing)...")

    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.25, gamma=2.0):
            super().__init__()
            self.alpha, self.gamma = alpha, gamma
        def forward(self, inputs, targets):
            bce = nn.BCEWithLogitsLoss(reduction='none')(inputs, targets)
            pt = torch.where(targets == 1, torch.sigmoid(inputs), 1 - torch.sigmoid(inputs))
            return (self.alpha * (1 - pt) ** self.gamma * bce).mean()
    
    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(22000, 256), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 1))
        def forward(self, x): return self.net(x)
    
    gkf, y_true_all, y_proba_all = GroupKFold(N_SPLITS), [], []
    criterion = FocalLoss()
    
    for fold, (tr, te) in enumerate(gkf.split(X, y, groups)):
        # Normalize per-fold (use training stats)
        X_tr_mean, X_tr_std = X[tr].mean(), X[tr].std() + 1e-8
        X_tr = (X[tr] - X_tr_mean) / X_tr_std
        X_te = (X[te] - X_tr_mean) / X_tr_std
        
        X_tr_t = torch.FloatTensor(X_tr)
        y_tr_t = torch.FloatTensor(y[tr]).unsqueeze(1)
        X_te_t = torch.FloatTensor(X_te)
        
        model = MLP()
        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=32, shuffle=True)
        
        
        best_f1, patience, best_proba, best_state = 0, 0, None, None

        for epoch in range(50):
            model.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                opt.step()
            
            model.eval()
            with torch.no_grad():
                logits = model(X_te_t).detach().numpy().flatten()
                proba = expit(logits)
                f1 = f1_score(y[te], (proba >= 0.5).astype(int), zero_division=0)
                
                print(f"    Fold {fold+1}/{N_SPLITS} - Epoch {epoch+1:2d}/50 | F1: {f1:.4f}")
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_proba = proba.copy()
                    best_state = model.state_dict().copy()
                    patience = 0
                else:
                    patience += 1
                    if patience >= 10:
                        print(f"    Early stop at epoch {epoch+1}")
                        break
                    
        # Save best model state for fold
        y_proba_all.extend(best_proba)
        y_true_all.extend(y[te])
        print(f" Fold {fold+1}/{N_SPLITS} - F1: {best_f1:.4f}")
    
    metrics = compute_metrics(np.array(y_true_all), np.array(y_proba_all))
    print_metrics(metrics, "MLP")
    
    # Final model on all data
    X_all_mean, X_all_std = X.mean(), X.std() + 1e-8
    X_all = (X - X_all_mean) / X_all_std
    X_all_t = torch.FloatTensor(X_all)
    y_all_t = torch.FloatTensor(y).unsqueeze(1)
    
    final = MLP()
    opt = torch.optim.Adam(final.parameters(), lr=0.001, weight_decay=1e-5)
    loader = DataLoader(TensorDataset(X_all_t, y_all_t), batch_size=32, shuffle=True)
    
    for _ in range(30):
        final.train()
        for xb, yb in loader:
            opt.zero_grad()
            criterion(final(xb), yb).backward()
            opt.step()
    
    pickle.dump({
        'model_state': final.state_dict(),
        'mean': X_all_mean,
        'std': X_all_std,
        'threshold': metrics['threshold']
    }, open("models/mlp_model.pkl", 'wb'))
    
    return metrics

if __name__ == "__main__":
    main()
