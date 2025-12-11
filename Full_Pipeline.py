"""
COMPLETE CODE
Full code to extract features, train models, test models, and create ensemble.
"""
from extract_features import main as extract_main
from train_models import main as train_main
from test_models import main as test_main
from ensemble import main as ensemble_main

def main():
    """Run full pipeline."""
    print("\n" + "="*70)
    print("FSCV PIPELINE - FULL RUN")
    print("="*70)
    
    print("\n[1/4] Extract features...")
    extract_main()
    
    print("\n[2/4] Train models...")
    train_main(selected=['rf', 'xgb', 'mlp'])
    
    print("\n[3/4] Test models...")
    test_main(selected=['rf', 'xgb', 'mlp'])
    
    print("\n[4/4] Ensemble...")
    ensemble_main()
    
    print("\n✓ Complete! Run: python analyse_complete.py")

if __name__ == "__main__":
    main()