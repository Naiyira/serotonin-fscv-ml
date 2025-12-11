"""FSCV Window Generator """

import os
import numpy as np
import pandas as pd

# CONFIGURATION - CHANGE THIS TO MATCH YOUR FILES
PLOT_DIR, LABELS_CSV = "All_Colour", "FSCV_Labels_Nov.csv"
WINDOW_DIR, FSCV_HZ = "window_arrays", 10.0
WINDOW_FRAMES, STRIDE = int(2.0 * FSCV_HZ), 5
BG_FRAMES, MAX_NOTHING = int(5.0 * FSCV_HZ), 50

def load_arr(path):
    arr = np.load(path) if path.endswith('.npy') else np.loadtxt(path)
    return arr[np.newaxis, :] if arr.ndim == 1 else arr

def process_serotonin_file(arr, fname, file_id, group_id, file_labels, meta_rows, w_counter):
    """Extract serotonin + nothing windows from one serotonin file."""
    nT = arr.shape[1]
    
    for _, row in file_labels.iterrows():
        f_start, f_end = int(row['start_time'] * FSCV_HZ), int(row['end_time'] * FSCV_HZ)
        
        # Serotonin windows
        for f0 in range(f_start, max(f_start, f_end - WINDOW_FRAMES + 1), STRIDE):
            window = arr[:, f0:f0+WINDOW_FRAMES]
            if window.shape[1] != WINDOW_FRAMES: continue
            w_counter[fname] = w_counter.get(fname, 0) + 1
            wid = f"{file_id}_w{w_counter[fname]:04d}"
            np.save(f"{WINDOW_DIR}/{wid}.npy", window)
            meta_rows.append({'window_id': wid, 'file_id': file_id, 'group_id': group_id, 'label': 1, 'start_frame': int(f0), 'end_frame': int(f0+WINDOW_FRAMES)})
        
        # Nothing windows (outside serotonin)
        for f_start_int, f_end_int in [(0, f_start), (f_end, nT)]:
            positions = list(range(f_start_int, f_end_int - WINDOW_FRAMES + 1, STRIDE))
            for f0 in np.linspace(0, len(positions)-1, min(len(positions), MAX_NOTHING), dtype=int):
                f0 = positions[int(f0)]
                window = arr[:, f0:f0+WINDOW_FRAMES]
                if window.shape[1] != WINDOW_FRAMES: continue
                w_counter[fname] = w_counter.get(fname, 0) + 1
                wid = f"{file_id}_w{w_counter[fname]:04d}"
                np.save(f"{WINDOW_DIR}/{wid}.npy", window)
                meta_rows.append({'window_id': wid, 'file_id': file_id, 'group_id': group_id, 'label': 0, 'start_frame': int(f0), 'end_frame': int(f0+WINDOW_FRAMES)})

def main():
    print("=" * 70); print("FSCV WINDOW GENERATOR"); print("=" * 70)
    os.makedirs(WINDOW_DIR, exist_ok=True)
    
    # Load labels
    meta = pd.read_csv(LABELS_CSV)
    meta = meta[meta['label'].isin([0, 1])].copy()
    meta['label'] = meta['label'].astype(int)
    
    nothing_files = set(meta[meta['label']==0]['plot_file'].unique())
    sero_files = set(meta[meta['label']==1]['plot_file'].unique())
    available = {f for f in os.listdir(PLOT_DIR) if f.lower().endswith(('.npy', '.txt', '.csv'))}
    
    print(f"\nFiles: {len(nothing_files)} nothing, {len(sero_files)} serotonin")
    
    meta_rows, w_counter = [], {}
    
    # Process nothing files
    print("Processing nothing files...")
    for fname in sorted(nothing_files & available):
        try:
            arr = load_arr(os.path.join(PLOT_DIR, fname))
            arr = arr - arr[:, :BG_FRAMES].mean(axis=1, keepdims=True)  # BG subtract
            file_id = fname[:-4]
            group_id = file_id.split('_')[0]
            
            nT = arr.shape[1]
            positions = list(range(0, nT - WINDOW_FRAMES + 1, STRIDE))
            for f0 in np.linspace(0, len(positions)-1, min(len(positions), MAX_NOTHING), dtype=int):
                f0 = positions[int(f0)]
                window = arr[:, f0:f0+WINDOW_FRAMES]
                if window.shape[1] != WINDOW_FRAMES: continue
                w_counter[fname] = w_counter.get(fname, 0) + 1
                wid = f"{file_id}_w{w_counter[fname]:04d}"
                np.save(f"{WINDOW_DIR}/{wid}.npy", window)
                meta_rows.append({'window_id': wid, 'file_id': file_id, 'group_id': group_id, 'label': 0, 'start_frame': int(f0), 'end_frame': int(f0+WINDOW_FRAMES)})
        except: pass
    
    # Process serotonin files
    print("Processing serotonin files...")
    for fname in sorted(sero_files & available):
        try:
            arr = load_arr(os.path.join(PLOT_DIR, fname))
            arr = arr - arr[:, :BG_FRAMES].mean(axis=1, keepdims=True)
            file_id = fname[:-4]
            group_id = file_id.split('_')[0]
            file_labels = meta[(meta['plot_file'] == fname) & (meta['label'] == 1)]
            process_serotonin_file(arr, fname, file_id, group_id, file_labels, meta_rows, w_counter)
        except: pass
    
    # Save
    df = pd.DataFrame(meta_rows)
    for col in ['window_id', 'file_id', 'group_id']: df[col] = df[col].astype(str)
    df['label'] = df['label'].astype(int)
    df.to_csv("windows_metadata_V2.csv", index=False)
    
    print(f"\n{'='*70}\nSUMMARY\n{'='*70}")
    print(f"Total windows: {len(df)}")
    print(f"  Serotonin: {(df['label']==1).sum()}")
    print(f"  Nothing: {(df['label']==0).sum()}")
    print(f"Ratio: {(df['label']==0).sum()/(df['label']==1).sum():.1f}:1")
    print(f"\nSaved: windows_metadata_V2.csv, {WINDOW_DIR}/ ({len(df)} files)")

if __name__ == "__main__":
    main()
