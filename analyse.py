"""
analyse_complete_test.py 
Generates: roc_curves_test.jpg | pr_curves_test.jpg | confusion_matrices_test.jpg | 
           mlp_saliency.jpg | feature_importance_rf.jpg | feature_importance_xgb.jpg
"""

import os, json, pickle, torch, numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from scipy.special import expit
from scipy.stats import skew, kurtosis
import shap
import warnings; warnings.filterwarnings('ignore')

os.makedirs("figures", exist_ok=True)

# ----- SETUP -----
class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(22000, 256), torch.nn.ReLU(), torch.nn.Dropout(0.3),
                                       torch.nn.Linear(256, 64), torch.nn.ReLU(), torch.nn.Dropout(0.3), 
                                       torch.nn.Linear(64, 1))
    def forward(self, x): return self.net(x)

def feat(arr):
    V_START, V_END = 200, 400
    s = arr[V_START:V_END, :]; f = arr.flatten()
    return np.array([s.max(), s.mean(axis=1).argmax() + V_START, 
                     (s.mean(axis=1) > s.mean(axis=1).max() * 0.5).sum(), s.min(), 
                     np.abs(s).sum(), np.abs(arr).sum(), f.mean(), f.std(), 
                     skew(f), kurtosis(f), arr.mean(axis=0)[-5:].mean() - arr.mean(axis=0)[:5].mean(), 
                     arr.mean(axis=0).argmax()])

# ----- LOAD DATA -----
test_meta = pd.read_csv("windows_metadata_test.csv")
y_test = test_meta['label'].values
print(f"Test Set: {len(y_test)} samples ({(y_test==1).sum()} Serotonin, {(y_test==0).sum()} Nothing)")

X_feat = np.array([feat(np.load(f"window_arrays/{wid}.npy")) for wid in test_meta['window_id'].values])
X_raw = np.array([np.load(f"window_arrays/{wid}.npy").flatten() for wid in test_meta['window_id'].values])

# ----- GET PREDICTIONS -----
rf_data = pickle.load(open("models/rf_model.pkl", 'rb'))
rf_p = rf_data['model'].predict_proba(X_feat)[:, 1]

xgb_data = pickle.load(open("models/xgb_model.pkl", 'rb'))
xgb_p = xgb_data['model'].predict_proba(X_feat)[:, 1]

mlp_data = pickle.load(open("models/mlp_model.pkl", 'rb'))
mlp_m = MLP()
mlp_m.load_state_dict(mlp_data['model_state'])
mlp_m.eval()
X_norm = (X_raw - mlp_data['mean']) / (mlp_data['std'] + 1e-8)
with torch.no_grad(): mlp_p = expit(mlp_m(torch.FloatTensor(X_norm)).detach().numpy().flatten())

ens_p = (rf_p + xgb_p + mlp_p) / 3

preds = {'RF': rf_p, 'XGB': xgb_p, 'MLP': mlp_p, 'Ensemble': ens_p}
colors = {'RF': '#1f77b4', 'XGB': '#ff7f0e', 'MLP': '#2ca02c', 'Ensemble': '#d62728'}

# ----- 1. ROC CURVES (Single Plot, All Models) -----
print("\n[1/5] ROC Curves...")
plt.figure(figsize=(10, 8), dpi=600)
for name, p in preds.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, color=colors[name], lw=2.8, label=f'{name} (AUC={auc(fpr, tpr):.4f})')
plt.plot([0, 1], [0, 1], 'k--', lw=1.5, alpha=0.5, label='Chance')
plt.xlabel('False Positive Rate (FPR)', fontsize=12); plt.ylabel('True Positive Rate (TPR)', fontsize=12)
plt.title('ROC Curves - Test Set', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11); plt.grid(alpha=0.3)
plt.savefig("figures/roc_curves_test.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ roc_curves_test.jpg")

# ----- 2. PRECISION-RECALL CURVES -----
print("[2/5] Precision-Recall Curves...")
plt.figure(figsize=(10, 8), dpi=600)
for name, p in preds.items():
    prec, rec, _ = precision_recall_curve(y_test, p)
    plt.plot(rec, prec, color=colors[name], lw=2.8, label=f'{name} (AUC={auc(rec, prec):.4f})')
baseline = (y_test==1).sum() / len(y_test)
plt.axhline(y=baseline, color='k', linestyle='--', lw=1.5, alpha=0.5, label=f'Baseline ({baseline:.2f})')
plt.xlabel('Recall', fontsize=12); plt.ylabel('Precision', fontsize=12)
plt.title('Precision-Recall Curves - Test Set', fontsize=14, fontweight='bold')
plt.legend(loc='best', fontsize=11); plt.grid(alpha=0.3)
plt.savefig("figures/pr_curves_test.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ pr_curves_test.jpg")

# ----- 3. CONFUSION MATRICES (2x2 Grid) -----
print("[3/5] Confusion Matrices...")
fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=600)
for idx, (name, p) in enumerate(preds.items()):
    cm = confusion_matrix(y_test, (p >= 0.5).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=['Nothing', 'Serotonin']).plot(ax=axes.flat[idx], cmap='Blues', colorbar=False)
    axes.flat[idx].set_title(name, fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/confusion_matrices_test.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ confusion_matrices_test.jpg")

# ----- 4. MLP SALIENCY (Gradient-based) -----
print("[4/5] MLP Saliency...")
X_saliency = torch.FloatTensor(X_norm); X_saliency.requires_grad = True
logits = mlp_m(X_saliency).sum()
logits.backward()
saliency = np.abs(X_saliency.grad.detach().numpy()).mean(axis=0)

saliency_2d = saliency.reshape(1100, 20)  # 1100V × 20 time frames
plt.figure(figsize=(12, 6), dpi=600)
plt.imshow(saliency_2d, aspect='auto', cmap='hot', origin='lower')
plt.colorbar(label='Gradient Magnitude')
plt.xlabel('Time Frames', fontsize=12); plt.ylabel('Voltage Points', fontsize=12)
plt.title('MLP Saliency Map - Input Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/mlp_saliency.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ mlp_saliency.jpg")

# ----- 5A. RANDOM FOREST FEATURE IMPORTANCE (Permutation) -----
print("[5a/5] Random Forest Feature Importance...")
feat_names = ['Peak Height', 'Peak Voltage', 'Peak Width (FWHM)', 'Min Value', 'Abs Sum (Peak)', 'Abs Sum (Full)',
              'Mean', 'Std Dev', 'Skewness', 'Kurtosis', 'Temporal Slope', 'Max Time Index']

rf_perm = permutation_importance(rf_data['model'], X_feat, y_test, n_repeats=10, random_state=42, n_jobs=-1)
rf_imp = rf_perm.importances_mean
rf_imp_norm = rf_imp / rf_imp.max()  # scale so max feature = 1

rf_df = pd.DataFrame({'Feature': feat_names, 'Importance': rf_imp_norm}).sort_values('Importance', ascending=True)

plt.figure(figsize=(10, 6), dpi=600)
plt.barh(rf_df['Feature'], rf_df['Importance'], color='#1f77b4')
plt.xlabel('Feature Importance', fontsize=12)
plt.title('Random Forest - Feature Importance', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/feature_importance_rf.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ feature_importance_rf.jpg")

# ----- 5B. XGBOOST FEATURE IMPORTANCE (SHAP) -----
print("[5b/5] XGBoost Feature Importance (SHAP)...")
xgb_explainer = shap.TreeExplainer(xgb_data['model'])
xgb_shap = xgb_explainer.shap_values(X_feat)

# compute normalised importance
xgb_imp = np.abs(xgb_shap).mean(axis=0)
xgb_imp_norm = xgb_imp / xgb_imp.sum()

# plot simple normalised bar chart (no SHAP axis text)
xgb_df = pd.DataFrame({'Feature': feat_names, 'Importance': xgb_imp_norm}).sort_values('Importance', ascending=True)
plt.figure(figsize=(10, 6), dpi=600)
plt.barh(xgb_df['Feature'], xgb_df['Importance'], color='#ff7f0e')
plt.xlabel('Feature Importance', fontsize=12)
plt.title('XGBoost - Feature Importance (SHAP)', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig("figures/feature_importance_xgb.jpg", dpi=600, bbox_inches='tight')
plt.close()
print(" ✓ feature_importance_xgb.jpg")


print("\n✓ ANALYSIS COMPLETE - All 6 figures generated)\n")
