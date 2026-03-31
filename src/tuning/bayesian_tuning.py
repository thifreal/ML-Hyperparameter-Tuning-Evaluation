"""
Bayesian Optimization Module
Implements intelligent hyperparameter search using BayesSearchCV.
"""


import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from skopt import BayesSearchCV
from skopt.space import Integer, Real, Categorical

from src.utils.data_loader import DataLoader


class BayesianTuner:
    """Performs Bayesian optimization for sample-efficient hyperparameter search."""
    
    def __init__(self):
        """Initialize Bayesian optimization tuner."""
        self.model = RandomForestClassifier(random_state=42)
        self.search_spaces = None
        self.bayes_search = None
        self.best_params = None
        self.best_score = None
        self.search_time = None
    
    def create_search_spaces(self):
        """Create search spaces for Bayesian optimization."""
        self.search_spaces = {
            'n_estimators': Integer(50, 300),
            'max_depth': Integer(3, 20),
            'min_samples_split': Integer(2, 20),
            'min_samples_leaf': Integer(1, 10)
        }
        
        print("Search spaces created for Bayesian optimization")
        return self.search_spaces
    
    def run_bayesian_search(self, X_train, y_train):
        """Execute Bayesian optimization to find optimal hyperparameters."""
        print("\n" + "=" * 50)
        print("Running Bayesian Optimization")
        print("=" * 50)
        
        if self.search_spaces is None:
            self.create_search_spaces()
        
        start_time = time.time()
        
        self.bayes_search = BayesSearchCV(
            estimator=self.model,
            search_spaces=self.search_spaces,
            n_iter=25,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42
        )
        print("Starting Bayesian optimization (this may take a moment)...")
        self.bayes_search.fit(X_train, y_train)
        
        self.best_params = self.bayes_search.best_params_
        self.best_score = self.bayes_search.best_score_
        
        self.search_time = time.time() - start_time
        
        print(f"\nBayesian Search completed in {self.search_time:.2f} seconds")
        print(f"Best parameters: {self.best_params}")
        print(f"Best CV score: {self.best_score:.4f}")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the best model found by Bayesian optimization."""
        if self.bayes_search is None:
            print("Run bayesian_search first!")
            return None
        
        predictions = self.bayes_search.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print("\n" + "=" * 50)
        print("Bayesian Optimization Best Model Evaluation")
        print("=" * 50)
        print(f"Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Best Parameters: {self.best_params}")
        print(f"Search Time: {self.search_time:.2f} seconds")
        print("\nClassification Report:")
        print(classification_report(y_test, predictions,
                                   target_names=['No Churn', 'Churn']))
        print("=" * 50)
        
        return accuracy
    
    def save_results(self, test_accuracy, output_dir="results"):
        """Save Bayesian optimization results for comparison."""
        results = {
            'best_params': dict(self.best_params) if self.best_params else None,
            'best_cv_score': self.best_score,
            'test_accuracy': test_accuracy,
            'search_time': self.search_time
        }
        np.save(f'{output_dir}/bayesian_results.npy', results)
        print(f"Bayesian optimization results saved to {output_dir}/bayesian_results.npy")


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    loader.get_data_info()
    
    tuner = BayesianTuner()
    tuner.create_search_spaces()
    tuner.run_bayesian_search(X_train, y_train)
    
    accuracy = tuner.evaluate(X_test, y_test)
    if accuracy:
        tuner.save_results(accuracy)
