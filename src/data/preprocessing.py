"""Data preprocessing utilities for federated learning."""

import numpy as np
import torch
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """Data preprocessing utilities for federated learning."""
    
    def __init__(self, scaler_type: str = 'standard'):
        """Initialize data preprocessor.
        
        Args:
            scaler_type: Type of scaler ('standard', 'minmax', or 'none')
        """
        self.scaler_type = scaler_type
        self.scaler = None
        self.label_encoder = None
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'DataPreprocessor':
        """Fit the preprocessor.
        
        Args:
            X: Feature matrix
            y: Optional labels
            
        Returns:
            self: Fitted preprocessor
        """
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            self.scaler = None
        
        if self.scaler is not None:
            self.scaler.fit(X)
        
        if y is not None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(y)
        
        self.is_fitted = True
        return self
    
    def transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform data.
        
        Args:
            X: Feature matrix
            y: Optional labels
            
        Returns:
            tuple: (transformed_X, transformed_y)
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        X_transformed = X.copy()
        if self.scaler is not None:
            X_transformed = self.scaler.transform(X)
        
        y_transformed = None
        if y is not None and self.label_encoder is not None:
            y_transformed = self.label_encoder.transform(y)
        
        return X_transformed, y_transformed
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit and transform data.
        
        Args:
            X: Feature matrix
            y: Optional labels
            
        Returns:
            tuple: (transformed_X, transformed_y)
        """
        return self.fit(X, y).transform(X, y)
    
    def inverse_transform_labels(self, y: np.ndarray) -> np.ndarray:
        """Inverse transform labels.
        
        Args:
            y: Encoded labels
            
        Returns:
            np.ndarray: Original labels
        """
        if self.label_encoder is None:
            return y
        
        return self.label_encoder.inverse_transform(y)
    
    def get_feature_statistics(self, X: np.ndarray) -> Dict[str, Any]:
        """Get feature statistics.
        
        Args:
            X: Feature matrix
            
        Returns:
            dict: Feature statistics
        """
        return {
            'mean': np.mean(X, axis=0),
            'std': np.std(X, axis=0),
            'min': np.min(X, axis=0),
            'max': np.max(X, axis=0),
            'n_features': X.shape[1],
            'n_samples': X.shape[0]
        }


def normalize_features(X: np.ndarray, method: str = 'standard') -> np.ndarray:
    """Normalize features.
    
    Args:
        X: Feature matrix
        method: Normalization method ('standard', 'minmax', or 'none')
        
    Returns:
        np.ndarray: Normalized features
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        return X
    
    return scaler.fit_transform(X)


def split_data(
    X: np.ndarray, 
    y: np.ndarray, 
    test_size: float = 0.2, 
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split data into train and test sets.
    
    Args:
        X: Feature matrix
        y: Labels
        test_size: Test set size ratio
        random_state: Random seed
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def create_federated_splits(
    X: np.ndarray,
    y: np.ndarray,
    n_clients: int,
    split_method: str = 'random',
    alpha: float = 0.5,
    random_state: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create federated data splits.
    
    Args:
        X: Feature matrix
        y: Labels
        n_clients: Number of clients
        split_method: Split method ('random', 'dirichlet', 'quantity_skew')
        alpha: Dirichlet concentration parameter
        random_state: Random seed
        
    Returns:
        list: List of (X_client, y_client) tuples
    """
    np.random.seed(random_state)
    
    if split_method == 'random':
        # Random split
        indices = np.random.permutation(len(X))
        client_indices = np.array_split(indices, n_clients)
        
        client_data = []
        for indices in client_indices:
            client_data.append((X[indices], y[indices]))
        
        return client_data
    
    elif split_method == 'dirichlet':
        # Dirichlet distribution split
        n_classes = len(np.unique(y))
        class_proportions = np.random.dirichlet([alpha] * n_classes, n_clients)
        
        client_data = []
        for client_id in range(n_clients):
            client_indices = []
            
            for class_id in range(n_classes):
                class_indices = np.where(y == class_id)[0]
                n_samples = int(len(class_indices) * class_proportions[client_id, class_id])
                
                if n_samples > 0:
                    selected = np.random.choice(class_indices, size=n_samples, replace=False)
                    client_indices.extend(selected)
            
            if client_indices:
                client_data.append((X[client_indices], y[client_indices]))
            else:
                # Fallback to random split if no samples assigned
                indices = np.random.choice(len(X), size=len(X) // n_clients, replace=False)
                client_data.append((X[indices], y[indices]))
        
        return client_data
    
    elif split_method == 'quantity_skew':
        # Quantity skewed split
        quantity_proportions = np.random.dirichlet([alpha] * n_clients)
        samples_per_client = (quantity_proportions * len(X)).astype(int)
        
        # Ensure minimum samples per client
        samples_per_client = np.maximum(samples_per_client, 1)
        
        client_data = []
        start_idx = 0
        
        for n_samples in samples_per_client:
            end_idx = start_idx + n_samples
            client_data.append((X[start_idx:end_idx], y[start_idx:end_idx]))
            start_idx = end_idx
        
        return client_data
    
    else:
        raise ValueError(f"Unknown split method: {split_method}")
