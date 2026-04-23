"""Synthetic data generation for federated learning experiments."""

import numpy as np
import torch
from torch.utils.data import Dataset, TensorDataset
from typing import List, Tuple, Optional
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split


class SyntheticDataGenerator:
    """Generate synthetic datasets for federated learning experiments."""
    
    def __init__(self, seed: int = 42):
        """Initialize data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
    
    def generate_classification_data(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 2,
        n_informative: int = 5,
        n_redundant: int = 2,
        n_clusters_per_class: int = 1,
        class_sep: float = 1.0,
        flip_y: float = 0.01
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic classification data.
        
        Args:
            n_samples: Number of samples
            n_features: Number of features
            n_classes: Number of classes
            n_informative: Number of informative features
            n_redundant: Number of redundant features
            n_clusters_per_class: Number of clusters per class
            class_sep: Class separation
            flip_y: Label noise probability
            
        Returns:
            tuple: (X, y) feature matrix and labels
        """
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=n_redundant,
            n_classes=n_classes,
            n_clusters_per_class=n_clusters_per_class,
            class_sep=class_sep,
            flip_y=flip_y,
            random_state=self.seed
        )
        return X.astype(np.float32), y.astype(np.int64)
    
    def generate_regression_data(
        self,
        n_samples: int = 1000,
        n_features: int = 10,
        n_informative: int = 5,
        noise: float = 0.1,
        bias: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic regression data.
        
        Args:
            n_samples: Number of samples
            n_features: Number of features
            n_informative: Number of informative features
            noise: Noise level
            bias: Bias term
            
        Returns:
            tuple: (X, y) feature matrix and targets
        """
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            noise=noise,
            bias=bias,
            random_state=self.seed
        )
        return X.astype(np.float32), y.astype(np.float32)
    
    def generate_federated_data(
        self,
        n_clients: int = 10,
        samples_per_client: int = 100,
        n_features: int = 10,
        n_classes: int = 2,
        test_size: float = 0.2
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Generate federated datasets for multiple clients.
        
        Args:
            n_clients: Number of clients
            samples_per_client: Number of samples per client
            n_features: Number of features
            n_classes: Number of classes
            test_size: Test set size ratio
            
        Returns:
            list: List of (X_train, y_train, X_test, y_test) tuples for each client
        """
        client_data = []
        
        for client_id in range(n_clients):
            # Generate data for this client
            X, y = self.generate_classification_data(
                n_samples=samples_per_client,
                n_features=n_features,
                n_classes=n_classes
            )
            
            # Split into train/test
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=self.seed + client_id
            )
            
            client_data.append((X_train, y_train, X_test, y_test))
        
        return client_data


class NonIIDDataGenerator:
    """Generate non-IID data for federated learning experiments."""
    
    def __init__(self, seed: int = 42):
        """Initialize non-IID data generator.
        
        Args:
            seed: Random seed for reproducibility
        """
        self.seed = seed
        np.random.seed(seed)
    
    def generate_dirichlet_distributed_data(
        self,
        n_clients: int = 10,
        samples_per_client: int = 100,
        n_features: int = 10,
        n_classes: int = 2,
        alpha: float = 0.5,
        test_size: float = 0.2
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Generate non-IID data using Dirichlet distribution.
        
        Args:
            n_clients: Number of clients
            samples_per_client: Number of samples per client
            n_features: Number of features
            n_classes: Number of classes
            alpha: Dirichlet concentration parameter (lower = more non-IID)
            test_size: Test set size ratio
            
        Returns:
            list: List of (X_train, y_train, X_test, y_test) tuples for each client
        """
        # Generate global dataset
        generator = SyntheticDataGenerator(seed=self.seed)
        X_global, y_global = generator.generate_classification_data(
            n_samples=n_clients * samples_per_client,
            n_features=n_features,
            n_classes=n_classes
        )
        
        # Create Dirichlet distribution for class allocation
        class_proportions = np.random.dirichlet([alpha] * n_classes, n_clients)
        
        client_data = []
        start_idx = 0
        
        for client_id in range(n_clients):
            # Calculate number of samples per class for this client
            samples_per_class = (class_proportions[client_id] * samples_per_client).astype(int)
            
            # Ensure we have at least one sample per class
            samples_per_class = np.maximum(samples_per_class, 1)
            
            # Adjust if total exceeds samples_per_client
            if samples_per_class.sum() > samples_per_client:
                samples_per_class = (samples_per_class / samples_per_class.sum() * samples_per_client).astype(int)
                samples_per_class[-1] = samples_per_client - samples_per_class[:-1].sum()
            
            # Sample data for this client
            client_indices = []
            for class_id in range(n_classes):
                class_indices = np.where(y_global == class_id)[0]
                if len(class_indices) > 0:
                    selected = np.random.choice(
                        class_indices, 
                        size=min(samples_per_class[class_id], len(class_indices)),
                        replace=False
                    )
                    client_indices.extend(selected)
            
            # Get client data
            client_X = X_global[client_indices]
            client_y = y_global[client_indices]
            
            # Split into train/test
            X_train, X_test, y_train, y_test = train_test_split(
                client_X, client_y, test_size=test_size, random_state=self.seed + client_id
            )
            
            client_data.append((X_train, y_train, X_test, y_test))
        
        return client_data
    
    def generate_quantity_skewed_data(
        self,
        n_clients: int = 10,
        total_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 2,
        skew_factor: float = 0.5,
        test_size: float = 0.2
    ) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Generate data with quantity skew (different number of samples per client).
        
        Args:
            n_clients: Number of clients
            total_samples: Total number of samples
            n_features: Number of features
            n_classes: Number of classes
            skew_factor: Skew factor (lower = more skewed)
            test_size: Test set size ratio
            
        Returns:
            list: List of (X_train, y_train, X_test, y_test) tuples for each client
        """
        # Generate global dataset
        generator = SyntheticDataGenerator(seed=self.seed)
        X_global, y_global = generator.generate_classification_data(
            n_samples=total_samples,
            n_features=n_features,
            n_classes=n_classes
        )
        
        # Create quantity distribution using Dirichlet
        quantity_proportions = np.random.dirichlet([skew_factor] * n_clients)
        samples_per_client = (quantity_proportions * total_samples).astype(int)
        
        # Ensure minimum samples per client
        samples_per_client = np.maximum(samples_per_client, 10)
        
        client_data = []
        start_idx = 0
        
        for client_id in range(n_clients):
            end_idx = start_idx + samples_per_client[client_id]
            
            # Get client data
            client_X = X_global[start_idx:end_idx]
            client_y = y_global[start_idx:end_idx]
            
            # Split into train/test
            X_train, X_test, y_train, y_test = train_test_split(
                client_X, client_y, test_size=test_size, random_state=self.seed + client_id
            )
            
            client_data.append((X_train, y_train, X_test, y_test))
            start_idx = end_idx
        
        return client_data
