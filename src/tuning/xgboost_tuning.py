"""
XGBoost Early Stopping Module
Demonstrates early stopping techniques for efficient hyperparameter tuning.
"""

import numpy as np
import time
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.utils.data_loader import DataLoader


class XGBoostTuner:
    """Demonstrates XGBoost with early stopping for efficient training."""
    
    def __init__(self):
        """Initialize XGBoost tuner."""
        self.model = None
        self.best_params = None
        self.best_score = None
        self.train_time = None
        self.n_estimators_used = None
    
    def train_with_early_stopping(self, X_train, y_train, X_val, y_val):
        """Train XGBoost with early stopping."""
        print("\n" + "=" * 50)
        print("Training XGBoost with Early Stopping")
        print("=" * 50)
        
        start_time = time.time()
        
        self.model = XGBClassifier(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            eval_metric='logloss',
            early_stopping_rounds=20
        )
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        
        self.train_time = time.time() - start_time
        self.n_estimators_used = self.model.best_iteration + 1
        
        print(f"\nTraining completed in {self.train_time:.2f} seconds")
        print(f"Trees requested: 500")
        print(f"Trees actually used: {self.n_estimators_used} (early stopping)")
        print(f"Computational savings: {((500 - self.n_estimators_used) / 500 * 100):.1f}%")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the trained XGBoost model."""
        if self.model is None:
            print("Train the model first!")
            return None
        
        predictions = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print("\n" + "=" * 50)
        print("XGBoost Early Stopping Evaluation")
        print("=" * 50)
        print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Trees Used: {self.n_estimators_used}")
        print(f"Training Time: {self.train_time:.2f} seconds")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions,
                                   target_names=['No Churn', 'Churn']))
        print("=" * 50)
        
        return accuracy
    
    def compare_with_without_early_stopping(self, X_train, y_train, X_val, y_val, X_test, y_test):
        """Compare training with and without early stopping."""
        print("\n" + "=" * 60)
        print("COMPARISON: With vs Without Early Stopping")
        print("=" * 60)
        
        # Train without early stopping
        print("\n--- Without Early Stopping ---")
        model_full = XGBClassifier(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            eval_metric='logloss'
        )
        start = time.time()
        model_full.fit(X_train, y_train, verbose=False)
        time_full = time.time() - start
        acc_full = accuracy_score(y_test, model_full.predict(X_test))
        print(f"Time: {time_full:.2f}s | Trees: 500 | Accuracy: {acc_full:.4f}")
        
        # Train with early stopping
        print("\n--- With Early Stopping ---")
        model_early = XGBClassifier(
            n_estimators=500,
            learning_rate=0.1,
            max_depth=6,
            random_state=42,
            eval_metric='logloss',
            early_stopping_rounds=20
        )
        start = time.time()
        model_early.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        time_early = time.time() - start
        trees_used = model_early.best_iteration + 1
        acc_early = accuracy_score(y_test, model_early.predict(X_test))
        print(f"Time: {time_early:.2f}s | Trees: {trees_used} | Accuracy: {acc_early:.4f}")
        
        # Summary
        print("\n--- Summary ---")
        print(f"Time saved: {((time_full - time_early) / time_full * 100):.1f}%")
        print(f"Accuracy difference: {(acc_early - acc_full):.4f}")
        print("Early stopping achieves similar accuracy with less computation!")
        print("=" * 60)
    
    def save_results(self, test_accuracy, output_dir="results"):
        """Save XGBoost results for comparison."""
        results = {
            'test_accuracy': test_accuracy,
            'train_time': self.train_time,
            'n_estimators_used': self.n_estimators_used
        }
        np.save(f'{output_dir}/xgboost_results.npy', results)
        print(f"XGBoost results saved to {output_dir}/xgboost_results.npy")


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    loader.get_data_info()
    print(f"\nValidation set size: {len(X_val)} samples")
    
    tuner = XGBoostTuner()
    tuner.train_with_early_stopping(X_tr, y_tr, X_val, y_val)
    accuracy = tuner.evaluate(X_test, y_test)
    if accuracy:
        tuner.save_results(accuracy)
        tuner.compare_with_without_early_stopping(X_tr, y_tr, X_val, y_val, X_test, y_test)
