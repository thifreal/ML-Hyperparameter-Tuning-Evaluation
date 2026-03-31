# Development Guide

## Code Organization

### src/models/
Contains model implementations and baseline definitions.

**BaselineModel** - Simple RandomForest classifier
- Default parameters: 50 estimators, max_depth=3
- Used as performance baseline for comparison

### src/tuning/
Contains different hyperparameter tuning strategies.

**GridSearchTuning** - Exhaustive parameter search
- Tests all combinations: 3 × 4 × 3 = 36 combinations
- 5-fold CV: 180 model fits total
- Best for thorough exploration with limited parameter space

**RandomSearchTuning** - Random parameter sampling
- Tests 20 random combinations
- Good balance between exploration and speed
- Less memory intensive than grid search

**BayesianTuning** - Intelligent sample-efficient search
- Uses Gaussian Process for smart exploration
- Tests 25 iterations (not combinations)
- 5-fold CV: 125 model fits
- Most efficient for high-dimensional spaces

**ManualTuning** - Parameter-by-parameter exploration
- Tunes each parameter independently
- Useful for understanding parameter impacts
- Educational tool for learning relationships

**XGBoostTuning** - Alternative model with early stopping
- Demonstrates different algorithms
- Shows computational efficiency techniques
- Reduces tree count via early stopping

### src/utils/
Utility modules for data handling and evaluation.

**DataLoader** - Synthetic data generation
- Creates 1000 customer churn samples
- 20 features with class imbalance (60/40)
- Includes scaling and train-test split

**evaluate_models** - Results analysis
- Loads saved results from all methods
- Generates comparison tables
- Analyzes efficiency trade-offs

## Running the Code

### Sequential Execution
```bash
# One method at a time
python src/models/baseline_model.py
python src/tuning/grid_search_tuning.py
python src/tuning/random_search_tuning.py
python src/tuning/bayesian_tuning.py
```

### Parallel Execution
```bash
# All at once
python main.py
```

### Comparison Only
```bash
# Generate report from existing results
python src/utils/evaluate_models.py
```

## Result Files

All results saved as numpy dictionaries in `results/`:

```python
# Each result file contains:
{
    'best_params': {...},           # Best hyperparameters found
    'best_cv_score': 0.95,          # Cross-validation score
    'test_accuracy': 0.953,         # Final test accuracy
    'search_time': 45.2             # Time spent tuning (seconds)
}
```

## Adding New Tuning Methods

### Step 1: Create Tuner Class
```python
# src/tuning/new_method_tuning.py
class NewTuner:
    def __init__(self):
        self.model = None
        self.best_params = None
        self.search_time = None
    
    def run_search(self, X_train, y_train):
        # Implementation
        pass
    
    def evaluate(self, X_test, y_test):
        # Return accuracy
        pass
    
    def save_results(self, test_accuracy, output_dir="results"):
        results = {
            'best_params': self.best_params,
            'test_accuracy': test_accuracy,
            'search_time': self.search_time
        }
        np.save(f'{output_dir}/new_method_results.npy', results)
```

### Step 2: Update main.py
Add to the main execution flow:
```python
from src.tuning.new_method_tuning import NewTuner

# In main():
new_tuner = NewTuner()
new_tuner.run_search(X_train, y_train)
acc = new_tuner.evaluate(X_test, y_test)
if acc:
    new_tuner.save_results(acc)
```

### Step 3: Update evaluate_models.py
Add to load_results():
```python
files = {
    # ... existing files ...
    'new_method': 'results/new_method_results.npy'
}
```

## Hyperparameter Ranges

### RandomForest
- **n_estimators**: Number of trees (50-300)
- **max_depth**: Maximum tree depth (3-20)
- **min_samples_split**: Min samples to split node (2-20)
- **min_samples_leaf**: Min samples in leaf node (1-10)

### XGBoost
- **n_estimators**: Number of boosting rounds (100-500)
- **max_depth**: Tree depth (3-8)
- **learning_rate**: Shrinkage parameter (0.01-0.3)
- **subsample**: Row sampling ratio (0.5-1.0)
- **colsample_bytree**: Column sampling ratio (0.5-1.0)

## Performance Optimization

### For Faster Experimentation
```python
# Reduce dataset
X = X[:500]  # First 500 samples
y = y[:500]

# Fewer folds
cv_folds = 3  # Instead of 5

# Fewer iterations
n_iter = 10  # Instead of 25

# Parallel processing
n_jobs = -1  # Use all CPU cores
```

### For Better Results
```python
# Larger dataset
X = X[:all]  # Use full dataset

# More folds
cv_folds = 10  # More robust CV

# More iterations
n_iter = 100  # Deeper exploration

# Nested CV
# Use TimeSeriesSplit for temporal data
```

## Debugging

### Check Data Loading
```python
loader = DataLoader()
X, y = loader.load_data()
print(X.shape, y.shape)
print(np.bincount(y))
```

### Verify Imports
```bash
python -c "from src.models import BaselineModel; print('OK')"
```

### Check Results
```python
import numpy as np
results = np.load('results/baseline_results.npy', allow_pickle=True).item()
print(results)
```

## Common Issues

### 1. Import Errors
**Problem**: `ModuleNotFoundError: No module named 'src'`  
**Solution**: Run from project root: `cd ml-evaluate && python main.py`

### 2. Missing Dependencies
**Problem**: `ModuleNotFoundError: No module named 'skopt'`  
**Solution**: `pip install -r requirements.txt`

### 3. Out of Memory
**Problem**: Tuning too slow or crashes  
**Solution**: 
- Reduce dataset size
- Use fewer CV folds
- Reduce n_iter parameter

### 4. Results Missing
**Problem**: `comparison_results.npy not found`  
**Solution**: Run at least baseline first: `python src/models/baseline_model.py`

## Testing Checklist

- [ ] All imports work
- [ ] Data loads correctly
- [ ] Baseline model runs in <1 second
- [ ] Results directory created automatically
- [ ] Results files are numpy dictionaries
- [ ] Comparison report generates successfully
- [ ] Can run individual tuning methods
- [ ] Can run main.py successfully

## Performance Expectations

| Method | CV Time | Folds | Model Fits |
|--------|---------|-------|-----------|
| Baseline | <1s | - | 1 |
| Grid Search | ~120s | 5 | 180 |
| Random Search | ~60s | 5 | 100 |
| Bayesian | ~50s | 5 | 125 |
| Manual | ~30s | - | 15 |

*(Times on modern CPU with small dataset)*

## Research Extensions

### Implement
- Halving Grid Search
- Population Based Training
- Hyperband algorithm
- Optuna framework

### Analyze
- Parameter importance
- Interaction effects
- Optimization trajectories
- Convergence rates

### Evaluate
- Different base algorithms
- Real datasets
- Nested cross-validation
- Held-out test set

---

For questions or issues, refer to each module's docstrings and class documentation.
