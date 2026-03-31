"""
Random Search Tuning Module
Implements randomized hyperparameter search using RandomizedSearchCV.
"""
import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report

from src.utils.data_loader import DataLoader


class RandomSearchTuner:
    """Performs randomized search for hyperparameter optimization."""
    
    def __init__(self):
        """Initialize Random Search tuner with configuration."""
        self.model = RandomForestClassifier(random_state=42)
        self.param_dist = None
        self.random_search = None
        self.best_params = None
        self.best_score = None
        self.search_time = None
        self.cv_folds = 5
        self.n_iter = 20
    
    def create_param_distribution(self):
        """Create the parameter distribution for randomized search."""
        from scipy.stats import randint, uniform
        
        self.param_dist = {
            'n_estimators': randint(50, 300),
            'max_depth': [5, 10, 15, 20, None],
            'min_samples_split': randint(2, 20),
            'min_samples_leaf': randint(1, 10)
        }
        
        print(f"Parameter distribution created for {self.n_iter} random combinations")
        return self.param_dist
    
    def run_random_search(self, X_train, y_train):
        """Execute Random Search to find optimal hyperparameters."""
        print("\n" + "=" * 50)
        print("Running Random Search")
        print("=" * 50)
        
        if self.param_dist is None:
            self.create_param_distribution()
        
        start_time = time.time()
        
        self.random_search = RandomizedSearchCV(
            estimator=self.model,
            param_distributions=self.param_dist,
            n_iter=self.n_iter,
            cv=self.cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42
        )
        self.random_search.fit(X_train, y_train)
        self.best_params = self.random_search.best_params_
        self.best_score = self.random_search.best_score_
        
        self.search_time = time.time() - start_time
        
        print(f"\nRandom Search completed in {self.search_time:.2f} seconds")
        print(f"Best parameters: {self.best_params}")
        print(f"Best CV score: {self.best_score:.4f}")
    
    def evaluate(self, X_test, y_test):
        """Evaluate the best model found by Random Search."""
        if self.random_search is None:
            print("Run random_search first!")
            return None
        
        predictions = self.random_search.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        
        print("\n" + "=" * 50)
        print("Random Search Best Model Evaluation")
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
        """Save Random Search results for comparison."""
        results = {
            'best_params': self.best_params,
            'best_cv_score': self.best_score,
            'test_accuracy': test_accuracy,
            'search_time': self.search_time
        }
        np.save(f'{output_dir}/random_search_results.npy', results)
        print(f"Random Search results saved to {output_dir}/random_search_results.npy")


if __name__ == "__main__":
    import os
    os.makedirs('results', exist_ok=True)
    
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    loader.get_data_info()
    
    tuner = RandomSearchTuner()
    tuner.create_param_distribution()
    tuner.run_random_search(X_train, y_train)
    
    accuracy = tuner.evaluate(X_test, y_test)
    if accuracy:
        tuner.save_results(accuracy)
