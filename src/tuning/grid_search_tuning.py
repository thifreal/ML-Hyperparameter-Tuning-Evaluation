"""
Grid Search Tuning Module
Implements exhaustive hyperparameter search using GridSearchCV.
"""

import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report

from src.utils.data_loader import DataLoader


class GridSearchTuner:
    """Performs exhaustive grid search for hyperparameter optimization."""
    
    def __init__(self):
        """Initialize Grid Search tuner with configuration."""
        self.model = RandomForestClassifier(random_state=42)
        self.param_grid = None
        self.grid_search = None
        self.best_params = None
        self.best_score = None
        self.search_time = None
        self.cv_folds = 5
    
    def create_param_grid(self):
        """Create the parameter grid for exhaustive search."""
        self.param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10]
        }
        
        total_combinations = 1
        for values in self.param_grid.values():
            if values:
                total_combinations *= len(values)
        
        print(f"Parameter grid created with {total_combinations} combinations")
        print(f"With {self.cv_folds}-fold CV, this means {total_combinations * self.cv_folds} model fits")
        
        return self.param_grid
    
    def run_grid_search(self, X_train, y_train):
        """Execute Grid Search to find optimal hyperparameters."""
        print("\n" + "=" * 50)
        print("Running Grid Search")
        print("=" * 50)
        
        if self.param_grid is None:
            self.create_param_grid()
        
        start_time = time.time()
        
        self.grid_search = GridSearchCV(
            estimator=self.model,
            param_grid=self.param_grid,
            cv=self.cv_folds,
            scoring='accuracy',
            n_jobs=-1
        )
        self.grid_search.fit(X_train, y_train)
        self.best_params = self.grid_search.best_params_
        self.best_score = self.grid_search.best_score_
        
        self.search_time = time.time() - start_time
        
        print(f"\nGrid Search completed in {self.search_time:.2f} seconds")
        print(f"Best parameters: {self.best_params}")
        print(f"Best CV score: {self.best_score:.4f}")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the best model found by Grid Search."""
        if self.grid_search is None:
            print("Run grid_search first!")
            return None
        
        predictions = self.grid_search.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print("\n" + "=" * 50)
        print("Grid Search Best Model Evaluation")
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
        """Save Grid Search results for comparison."""
        results = {
            'best_params': self.best_params,
            'best_cv_score': self.best_score,
            'test_accuracy': test_accuracy,
            'search_time': self.search_time
        }
        np.save(f'{output_dir}/grid_search_results.npy', results)
        print(f"Grid Search results saved to {output_dir}/grid_search_results.npy")


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    loader.get_data_info()
    
    tuner = GridSearchTuner()
    tuner.create_param_grid()
    tuner.run_grid_search(X_train, y_train)
    
    accuracy = tuner.evaluate(X_test, y_test)
    if accuracy:
        tuner.save_results(accuracy)
