"""
Data Loader Module
Loads and preprocesses data for machine learning. Supports synthetic data generation
and loading from CSV files or sklearn datasets.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.datasets import make_classification, load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataLoader:
    """Flexible data loader supporting synthetic and real datasets."""
    
    def __init__(self, test_size=0.2, random_state=42):
        """Initialize data loader with configuration parameters.
        
        Args:
            test_size: Proportion of data to use for testing (0.2 = 80/20 split)
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
        
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.data_source = None
    
    def load_synthetic_data(self):
        """Generate synthetic customer churn dataset."""
        print("Generating synthetic dataset...")
        X, y = make_classification(
            n_samples=1000,
            n_features=20,
            n_informative=15,
            n_redundant=3,
            n_repeated=0,
            n_clusters_per_class=3,
            n_classes=2,
            weights=[0.6, 0.4],
            class_sep=1.0,
            flip_y=0.03,
            random_state=self.random_state
        )
        self.data_source = "Synthetic (make_classification)"
        return X, y
    
    def load_csv(self, filepath, target_column=None):
        """Load data from CSV file.
        
        Args:
            filepath: Path to CSV file
            target_column: Name of target column (last column if None)
            
        Returns:
            X, y: Feature matrix and target vector
        """
        print(f"Loading data from {filepath}...")
        df = pd.read_csv(filepath)
        
        if target_column is None:
            # Use last column as target
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            target_name = df.columns[-1]
        else:
            # Use specified column as target
            X = df.drop(columns=[target_column]).values
            y = df[target_column].values
            target_name = target_column
        
        self.data_source = f"CSV: {Path(filepath).name} (target: {target_name})"
        return X, y
    
    def load_sklearn_dataset(self, dataset_name='breast_cancer'):
        """Load dataset from sklearn.
        
        Args:
            dataset_name: One of 'breast_cancer', 'iris', 'wine', or 'churn'
            
        Returns:
            X, y: Feature matrix and target vector
        """
        print(f"Loading {dataset_name} dataset from sklearn...")
        
        datasets = {
            'breast_cancer': load_breast_cancer,
            'iris': load_iris,
            'wine': load_wine
        }
        
        if dataset_name not in datasets:
            raise ValueError(f"Dataset '{dataset_name}' not available. Choose from: {list(datasets.keys())}")
        
        dataset = datasets[dataset_name]()
        X, y = dataset.data, dataset.target
        self.data_source = f"sklearn: {dataset_name}"
        return X, y
    
    def load_data(self, source='synthetic', **kwargs):
        """Load and preprocess data from specified source.
        
        Args:
            source: 'synthetic', 'csv', or dataset name ('breast_cancer', 'iris', 'wine')
            **kwargs: Additional arguments based on source
                - For 'csv': filepath and optional target_column
                - For sklearn datasets: none required
                
        Examples:
            # Synthetic data
            loader.load_data(source='synthetic')
            
            # CSV file
            loader.load_data(source='csv', filepath='data/mydata.csv')
            loader.load_data(source='csv', filepath='data.csv', target_column='churn')
            
            # sklearn datasets
            loader.load_data(source='breast_cancer')
            loader.load_data(source='iris')
        """
        # Load data based on source
        if source == 'synthetic':
            X, y = self.load_synthetic_data()
        elif source == 'csv':
            filepath = kwargs.get('filepath')
            target_column = kwargs.get('target_column')
            if filepath is None:
                raise ValueError("filepath required for CSV source")
            X, y = self.load_csv(filepath, target_column)
        elif source in ['breast_cancer', 'iris', 'wine']:
            X, y = self.load_sklearn_dataset(source)
        else:
            raise ValueError(f"Unknown source: {source}")
        
        # Split and scale data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_data_info(self):
        """Print information about the loaded dataset."""
        if self.X_train is None:
            print("Data not loaded yet. Call load_data() first.")
            return
        
        print("=" * 60)
        print("DATASET INFORMATION")
        print("=" * 60)
        print(f"Source: {self.data_source}")
        print(f"Training samples: {len(self.X_train)}")
        print(f"Test samples: {len(self.X_test)}")
        print(f"Number of features: {self.X_train.shape[1]}")
        print(f"Number of classes: {len(np.unique(self.y_train))}")
        
        unique, counts = np.unique(self.y_train, return_counts=True)
        print(f"Class distribution (train):")
        for cls, count in zip(unique, counts):
            pct = (count / len(self.y_train)) * 100
            print(f"  Class {int(cls)}: {count} samples ({pct:.1f}%)")
        print("=" * 60)


if __name__ == "__main__":
    # Example 1: Load synthetic data (default)
    print("\n[Example 1] Loading synthetic data...")
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.load_data(source='synthetic')
    loader.get_data_info()
    
    # Example 2: Load breast cancer dataset from sklearn
    print("\n[Example 2] Loading breast_cancer dataset...")
    loader2 = DataLoader()
    X_train, X_test, y_train, y_test = loader2.load_data(source='breast_cancer')
    loader2.get_data_info()
    
    # Example 3: Load iris dataset from sklearn
    print("\n[Example 3] Loading iris dataset...")
    loader3 = DataLoader()
    X_train, X_test, y_train, y_test = loader3.load_data(source='iris')
    loader3.get_data_info()
    
    # Example 4: Load CSV file (uncomment and provide path)
    # print("\n[Example 4] Loading from CSV...")
    # loader4 = DataLoader()
    # X_train, X_test, y_train, y_test = loader4.load_data(
    #     source='csv',
    #     filepath='data/your_data.csv',
    #     target_column='target'  # optional
    # )
    # loader4.get_data_info()
