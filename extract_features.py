"""Extract features: balance → split 70/30 → train only."""

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis
from utils import RANDOM_STATE, BALANCE_RATIO

V_START, V_END = 200, 400

def extract(arr):
    sero = arr[V_START:V_END, :]
    flat = arr.flatten()
    return {
        'peak_current': sero.max(),
        'peak_voltage': sero.mean(axis=1).argmax() + V_START,
        'peak_width': (sero.mean(axis=1) > sero.mean(axis=1).max() * 0.5).sum(),
        'trough_current': sero.min(),
        'auc_sero': np.abs(sero).sum(),
        'auc_full': np.abs(arr).sum(),
        'mean': flat.mean(),
        'std': flat.std(),
        'skewness': skew(flat),
        'kurtosis': kurtosis(flat),
        'time_change': arr.mean(axis=0)[-5:].mean() - arr.mean(axis=0)[:5].mean(),
        'time_of_max': arr.mean(axis=0).argmax(),
    }

def main():
    print("Loading ALL windows from 900 files...")
    meta = pd.read_csv("windows_metadata.csv")
    
    print(f"Total: {len(meta)} windows")
    print(f"  Serotonin: {(meta['label']==1).sum()}")
    print(f"  Nothing: {(meta['label']==0).sum()}")
    
    # BALANCE: Keep all serotonin + 3x random nothing
    print("\nBalancing: all serotonin + 3× random nothing...")
    sero = meta[meta['label'] == 1]
    nothing = meta[meta['label'] == 0]
    
    np.random.seed(RANDOM_STATE)
    nothing = nothing.sample(min(len(nothing), 3 * len(sero)), random_state=RANDOM_STATE)
    balanced = pd.concat([sero, nothing]).reset_index(drop=True)
    
    print(f"Balanced set: {len(balanced)} windows")
    print(f"  Serotonin: {(balanced['label']==1).sum()}")
    print(f"  Nothing: {(balanced['label']==0).sum()}")
    print(f"  Ratio: {(balanced['label']==0).sum()/(balanced['label']==1).sum():.1f}:1")
    
    # SPLIT: 70/30 on balanced data
    print("\nSplitting 70% train / 30% test...")
    np.random.seed(RANDOM_STATE)
    train_mask = np.zeros(len(balanced), dtype=bool)
    train_mask[np.random.choice(len(balanced), int(0.7*len(balanced)), replace=False)] = True
    balanced['split'] = np.where(train_mask, 'train', 'test')
    
    print(f"  Train: {train_mask.sum()}")
    print(f"  Test: {(~train_mask).sum()}")
    
    # EXTRACT FEATURES from train set only
    print("Extracting features from train set...")
    train = balanced[balanced['split'] == 'train']
    
    features = pd.DataFrame([
        {**extract(np.load(f"window_arrays/{r['window_id']}.npy")),
         **r[['window_id', 'label', 'group_id']]}
        for _, r in train.iterrows()
    ])
    
    features.to_csv("features.csv", index=False)
    
    # SAVE TEST METADATA for later
    test = balanced[balanced['split'] == 'test']
    test[['window_id', 'file_id', 'group_id', 'label']].to_csv("windows_metadata_test.csv", index=False)
    
    print(f"\n✓ features.csv ({len(features)} samples, {len(features.columns)-3} features)")
    print(f"✓ windows_metadata_test.csv ({len(test)} samples)")

if __name__ == "__main__":
    main()
