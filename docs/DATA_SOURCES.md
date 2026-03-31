# Using Different Data Sources

This guide explains how to use different data sources with the ML Hyperparameter Tuning project.

## Quick Start

### Default: Synthetic Data
```bash
python main.py
```

### sklearn Built-in Datasets
```bash
python main.py --source breast_cancer
python main.py --source iris
python main.py --source wine
```

### Your Own CSV File
```bash
python main.py --source csv --csv-path path/to/your/data.csv
```

## Data Source Options

### 1. Synthetic Data (Default)

**Command:**
```bash
python main.py
# or explicitly
python main.py --source synthetic
```

**Characteristics:**
- 1,000 samples
- 20 features
- Binary classification (class 0 and 1)
- 60% class 0, 40% class 1
- Auto-generated, no file needed

**Use Case:** Testing, benchmarking, reproducible experiments

---

### 2. sklearn Benchmark Datasets

#### Breast Cancer Dataset
```bash
python main.py --source breast_cancer
```
- **Samples:** 569
- **Features:** 30 (all numeric)
- **Target:** Binary (malignant=1, benign=0)
- **Use Case:** Real-world medical classification

#### Iris Dataset
```bash
python main.py --source iris
```
- **Samples:** 150
- **Features:** 4 (sepal length, width, petal length, width)
- **Target:** Multi-class (3 species)
- **Use Case:** Beginner-friendly dataset

#### Wine Dataset
```bash
python main.py --source wine
```
- **Samples:** 178
- **Features:** 13 (chemical properties)
- **Target:** Multi-class (3 cultivars)
- **Use Case:** Real-world classification

---

### 3. Custom CSV Files

#### Basic Usage (Last Column as Target)
```bash
python main.py --source csv --csv-path data/sample_data.csv
```

The loader assumes the **last column** is your target variable.

**CSV Format:**
```csv
feature1,feature2,feature3,...,featureN,target
0.5,0.2,0.8,...,0.6,0
0.6,0.3,0.7,...,0.7,0
0.4,0.1,0.9,...,0.5,1
...
```

#### Specify Target Column
```bash
python main.py --source csv --csv-path data/sales.csv --target churn
```

Use this when target is **not** the last column.

**CSV Format (Example):**
```csv
customer_id,age,income,purchases,churn
1,25,30000,5,0
2,35,50000,15,0
3,45,20000,2,1
...
```

### Loading CSV in Code

```python
from src.utils.data_loader import DataLoader

# Option 1: Last column as target
loader = DataLoader()
X_train, X_test, y_train, y_test = loader.load_data(
    source='csv',
    filepath='data/mydata.csv'
)

# Option 2: Specify target column
loader = DataLoader()
X_train, X_test, y_train, y_test = loader.load_data(
    source='csv',
    filepath='data/mydata.csv',
    target_column='my_target'
)

loader.get_data_info()
```

---

## Data Requirements

### Supported Data Types
- **Numeric features only** (float or int)
- **Target variable:** Binary or multi-class (will be converted to integers)
- **Missing values:** Not handled (preprocess before loading)

### Data Preparation Checklist

Before using a CSV file:

- [ ] Remove categorical columns or encode them
- [ ] Handle missing values (remove or fill)
- [ ] Ensure target is numeric (0, 1, 2, ... or similar)
- [ ] No header issues (use proper column names)
- [ ] Data is clean and validated

### Example: Preprocessing (Pandas)

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load raw data
df = pd.read_csv('raw_data.csv')

# Handle missing values
df = df.dropna()

# Encode categorical variables
le = LabelEncoder()
df['category'] = le.fit_transform(df['category'])

# Save cleaned data
df.to_csv('clean_data.csv', index=False)

# Now use with the project
# python main.py --source csv --csv-path clean_data.csv --target target_column
```

---

## Practical Examples

### Example 1: Binary Classification with CSV

1. Create `data/churn.csv`:
```csv
age,tenure,monthly_charges,total_charges,churn
25,12,65.5,786,0
30,24,85.0,2040,0
35,6,45.5,273,1
...
```

2. Run:
```bash
python main.py --source csv --csv-path data/churn.csv --target churn
```

### Example 2: Multi-Class Classification

1. Create `data/iris_custom.csv`:
```csv
sepal_length,sepal_width,petal_length,petal_width,species
5.1,3.5,1.4,0.2,0
4.9,3.0,1.4,0.2,0
7.0,3.2,4.7,1.4,1
...
```

2. Run:
```bash
python main.py --source csv --csv-path data/iris_custom.csv --target species
```

### Example 3: Testing Multiple Datasets

```bash
# Test with synthetic data
python main.py

# Test with breast cancer
python main.py --source breast_cancer

# Test with your data
python main.py --source csv --csv-path data/my_data.csv
```

Compare results across different datasets to evaluate algorithm stability!

---

## Data Loading in Scripts

### Using Individual Scripts with Custom Data

```python
# In any tuning script
from src.utils.data_loader import DataLoader
from src.tuning.grid_search_tuning import GridSearchTuner

# Load your CSV
loader = DataLoader()
X_train, X_test, y_train, y_test = loader.load_data(
    source='csv',
    filepath='data/my_data.csv',
    target_column='target'
)
loader.get_data_info()

# Use with tuning
tuner = GridSearchTuner()
tuner.create_param_grid()
tuner.run_grid_search(X_train, y_train)
accuracy = tuner.evaluate(X_test, y_test)
tuner.save_results(accuracy)
```

---

## Troubleshooting

### "CSV file not found"
```
Error: [Errno 2] No such file or directory: 'data/mydata.csv'
```
**Solution:** Check file path. Use absolute path if needed:
```bash
python main.py --source csv --csv-path C:\full\path\to\data.csv
```

### "Target column not found"
```
Error: KeyError: 'churn'
```
**Solution:** Check column name spelling and encoding. Use CSV without --target to use last column:
```bash
python main.py --source csv --csv-path data/data.csv
```

### "Expected float, got string"
```
Error: could not convert string to float
```
**Solution:** CSV contains categorical variables. Encode them first:
```python
from sklearn.preprocessing import LabelEncoder
df['category'] = LabelEncoder().fit_transform(df['category'])
```

### "Class mismatch error"
```
Error: stratify has incorrect number of classes
```
**Solution:** Ensure target is binary or multi-class with at least 2 samples of each class. Check with:
```bash
python -c "
import pandas as pd
df = pd.read_csv('data.csv')
print(df.iloc[:,-1].value_counts())
"
```

---

## Performance Tips

- **Large files** (>100k rows): May take longer. Start with subset: `df = pd.read_csv(...).head(10000)`
- **Many features** (>100): Consider feature selection
- **Imbalanced classes**: Results may vary. Check class distribution with `get_data_info()`
- **Different scales:** Data is automatically scaled by DataLoader

---

## Adding New Data Sources

To add a new built-in dataset, edit `src/utils/data_loader.py`:

```python
def load_sklearn_dataset(self, dataset_name='breast_cancer'):
    datasets = {
        'breast_cancer': load_breast_cancer,
        'iris': load_iris,
        'wine': load_wine,
        'your_new_dataset': load_your_dataset  # Add here
    }
    ...
```

---

**Happy experimenting!** 🚀

For questions or issues, check the main README.md or the DEVELOPMENT.md guide.
