"""
Manual Tuning Module
Implements manual hyperparameter adjustment to understand parameter impacts.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from src.utils.data_loader import DataLoader


class ManualTuner:
    """Performs manual hyperparameter tuning to observe individual parameter effects."""
    
    def __init__(self):
        """Initialize the manual tuner with parameter ranges to explore."""
        self.n_estimators_range = [50, 100, 150, 200, 250]
        self.max_depth_range = [5, 10, 15, 20, None]
        self.min_samples_split_range = [2, 5, 10, 15, 20]
        
        self.results = {
            'n_estimators': [],
            'max_depth': [],
            'min_samples_split': []
        }
    
    def tune_n_estimators(self, X_train, y_train, X_test, y_test):
        """Test different values for n_estimators parameter."""
        print("\n" + "=" * 50)
        print("Tuning n_estimators")
        print("=" * 50)
        
        for n in self.n_estimators_range:
            model = RandomForestClassifier(n_estimators=n, random_state=42)
            model.fit(X_train, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test))
            self.results['n_estimators'].append({'value': n, 'accuracy': accuracy})
            print(f"n_estimators={n}: Accuracy = {accuracy:.4f}")
    
    def tune_max_depth(self, X_train, y_train, X_test, y_test):
        """Test different values for max_depth parameter."""
        print("\n" + "=" * 50)
        print("Tuning max_depth")
        print("=" * 50)
        
        for depth in self.max_depth_range:
            model = RandomForestClassifier(max_depth=depth, random_state=42)
            model.fit(X_train, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test))
            self.results['max_depth'].append({'value': depth, 'accuracy': accuracy})
            print(f"max_depth={depth}: Accuracy = {accuracy:.4f}")
    
    def tune_min_samples_split(self, X_train, y_train, X_test, y_test):
        """Test different values for min_samples_split parameter."""
        print("\n" + "=" * 50)
        print("Tuning min_samples_split")
        print("=" * 50)
        
        for samples in self.min_samples_split_range:
            model = RandomForestClassifier(min_samples_split=samples, random_state=42)
            model.fit(X_train, y_train)
            accuracy = accuracy_score(y_test, model.predict(X_test))
            self.results['min_samples_split'].append({'value': samples, 'accuracy': accuracy})
            print(f"min_samples_split={samples}: Accuracy = {accuracy:.4f}")
    
    def get_best_params(self):
        """Find the best value for each parameter based on accuracy."""
        best_params = {}
        
        for param_name, results in self.results.items():
            if results:
                best = max(results, key=lambda x: x['accuracy'])
                best_params[param_name] = best
                print(f"Best {param_name}: {best['value']} (Accuracy: {best['accuracy']:.4f})")
        
        return best_params
    
    def save_results(self, output_dir="results"):
        """Save manual tuning results."""
        np.save(f'{output_dir}/manual_tuning_results.npy', self.results)
        print(f"\nManual tuning results saved to {output_dir}/manual_tuning_results.npy")


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    loader.get_data_info()
    
    tuner = ManualTuner()
    tuner.tune_n_estimators(X_train, y_train, X_test, y_test)
    tuner.tune_max_depth(X_train, y_train, X_test, y_test)
    tuner.tune_min_samples_split(X_train, y_train, X_test, y_test)
    
    print("\n" + "=" * 50)
    print("Manual Tuning Summary")
    print("=" * 50)
    tuner.get_best_params()
    tuner.save_results()
