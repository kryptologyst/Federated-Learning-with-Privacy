"""Federated dataset classes for distributed learning."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Tuple, Optional, Dict, Any
import numpy as np


class ClientDataset(Dataset):
    """Dataset class for individual client data."""
    
    def __init__(self, X: np.ndarray, y: np.ndarray, transform: Optional[Any] = None):
        """Initialize client dataset.
        
        Args:
            X: Feature matrix
            y: Labels
            transform: Optional data transformation
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.transform = transform
    
    def __len__(self) -> int:
        """Get dataset length."""
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get item by index.
        
        Args:
            idx: Item index
            
        Returns:
            tuple: (features, label)
        """
        x = self.X[idx]
        y = self.y[idx]
        
        if self.transform:
            x = self.transform(x)
        
        return x, y


class FederatedDataset:
    """Federated dataset manager for multiple clients."""
    
    def __init__(
        self,
        client_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        batch_size: int = 32,
        shuffle: bool = True
    ):
        """Initialize federated dataset.
        
        Args:
            client_data: List of (X_train, y_train, X_test, y_test) tuples
            batch_size: Batch size for data loaders
            shuffle: Whether to shuffle training data
        """
        self.client_data = client_data
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_clients = len(client_data)
        
        # Create datasets and data loaders for each client
        self.client_datasets = {}
        self.client_loaders = {}
        
        for client_id, (X_train, y_train, X_test, y_test) in enumerate(client_data):
            # Training dataset
            train_dataset = ClientDataset(X_train, y_train)
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=shuffle,
                drop_last=False
            )
            
            # Test dataset
            test_dataset = ClientDataset(X_test, y_test)
            test_loader = DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False
            )
            
            self.client_datasets[client_id] = {
                'train': train_dataset,
                'test': test_dataset
            }
            
            self.client_loaders[client_id] = {
                'train': train_loader,
                'test': test_loader
            }
    
    def get_client_loader(self, client_id: int, split: str = 'train') -> DataLoader:
        """Get data loader for specific client.
        
        Args:
            client_id: Client identifier
            split: Data split ('train' or 'test')
            
        Returns:
            DataLoader: Data loader for the client
        """
        if client_id not in self.client_loaders:
            raise ValueError(f"Client {client_id} not found")
        
        if split not in self.client_loaders[client_id]:
            raise ValueError(f"Split {split} not found for client {client_id}")
        
        return self.client_loaders[client_id][split]
    
    def get_client_dataset(self, client_id: int, split: str = 'train') -> ClientDataset:
        """Get dataset for specific client.
        
        Args:
            client_id: Client identifier
            split: Data split ('train' or 'test')
            
        Returns:
            ClientDataset: Dataset for the client
        """
        if client_id not in self.client_datasets:
            raise ValueError(f"Client {client_id} not found")
        
        if split not in self.client_datasets[client_id]:
            raise ValueError(f"Split {split} not found for client {client_id}")
        
        return self.client_datasets[client_id][split]
    
    def get_global_test_loader(self) -> DataLoader:
        """Get global test data loader (all clients combined).
        
        Returns:
            DataLoader: Global test data loader
        """
        # Combine all test data
        all_X_test = []
        all_y_test = []
        
        for client_id in range(self.n_clients):
            test_dataset = self.client_datasets[client_id]['test']
            all_X_test.append(test_dataset.X)
            all_y_test.append(test_dataset.y)
        
        # Concatenate all test data
        global_X_test = torch.cat(all_X_test, dim=0)
        global_y_test = torch.cat(all_y_test, dim=0)
        
        # Create global test dataset
        global_test_dataset = ClientDataset(
            global_X_test.numpy(), 
            global_y_test.numpy()
        )
        
        # Create global test loader
        global_test_loader = DataLoader(
            global_test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False
        )
        
        return global_test_loader
    
    def get_client_statistics(self) -> Dict[int, Dict[str, Any]]:
        """Get statistics for each client.
        
        Returns:
            dict: Client statistics
        """
        stats = {}
        
        for client_id in range(self.n_clients):
            train_dataset = self.client_datasets[client_id]['train']
            test_dataset = self.client_datasets[client_id]['test']
            
            # Calculate class distribution
            train_classes, train_counts = torch.unique(train_dataset.y, return_counts=True)
            test_classes, test_counts = torch.unique(test_dataset.y, return_counts=True)
            
            stats[client_id] = {
                'train_samples': len(train_dataset),
                'test_samples': len(test_dataset),
                'train_class_distribution': dict(zip(train_classes.tolist(), train_counts.tolist())),
                'test_class_distribution': dict(zip(test_classes.tolist(), test_counts.tolist())),
                'total_samples': len(train_dataset) + len(test_dataset)
            }
        
        return stats
    
    def __len__(self) -> int:
        """Get number of clients."""
        return self.n_clients
    
    def __iter__(self):
        """Iterate over clients."""
        for client_id in range(self.n_clients):
            yield client_id, self.client_loaders[client_id]
