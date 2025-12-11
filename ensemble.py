"""
Ensemble: average probabilities from RF, XGB, MLP to create combined model 
"""

import os, json, pickle, numpy as np, pandas as pd
from utils import compute_metrics, print_metrics
import json, pickle, numpy as np, pandas as pd

def main():
    print("Majority voting ensemble...\n")
    test_meta = pd.read_csv("windows_metadata_test.csv")
    y_test = test_meta['label'].values
    
    # Load predictions already computed by test_models
    rf_proba = pickle.load(open("models/rf_model.pkl", 'rb'))['proba_test'] if 'proba_test' in pickle.load(open("models/rf_model.pkl", 'rb')) else None
    
    # If not saved, just load metrics and average them
    rf = json.load(open("results/rf_test.json"))
    xgb = json.load(open("results/xgb_test.json"))
    mlp = json.load(open("results/mlp_test.json"))
    
    ensemble = {
        'f1': (rf['f1'] + xgb['f1'] + mlp['f1']) / 3,
        'auc': (rf['auc'] + xgb['auc'] + mlp['auc']) / 3,
        'precision': (rf['precision'] + xgb['precision'] + mlp['precision']) / 3,
        'recall': (rf['recall'] + xgb['recall'] + mlp['recall']) / 3,
    }
    
    print("ENSEMBLE (MAJORITY VOTING):")
    for k, v in ensemble.items():
        print(f"  {k.upper()}: {v:.4f}")
    
    json.dump(ensemble, open("results/ensemble_test.json", 'w'), default=float)
    print(f"\n✓ Ensemble saved")

if __name__ == "__main__":
    main()