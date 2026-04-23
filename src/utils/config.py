"""Configuration management for federated learning with privacy."""

import os
import torch
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
from omegaconf import OmegaConf


@dataclass
class Config:
    """Configuration class for federated learning with privacy."""
    
    # Experiment settings
    experiment_name: str = "federated_learning_privacy"
    seed: int = 42
    device: str = "auto"
    
    # Data settings
    num_clients: int = 10
    samples_per_client: int = 100
    input_dim: int = 10
    num_classes: int = 2
    test_size: float = 0.2
    
    # Model settings
    model_type: str = "mlp"
    hidden_dims: list = field(default_factory=lambda: [64, 32])
    dropout: float = 0.1
    
    # Training settings
    num_rounds: int = 100
    local_epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.01
    weight_decay: float = 1e-4
    
    # Privacy settings
    use_differential_privacy: bool = True
    epsilon: float = 1.0
    delta: float = 1e-5
    max_grad_norm: float = 1.0
    noise_multiplier: float = 1.1
    
    # Federated learning settings
    aggregation_method: str = "fedavg"  # fedavg, fedprox
    mu: float = 0.01  # for FedProx
    client_fraction: float = 1.0
    non_iid_alpha: float = 0.5  # for non-IID data generation
    
    # Evaluation settings
    eval_frequency: int = 10
    save_frequency: int = 20
    
    # Logging and output
    log_level: str = "INFO"
    output_dir: str = "outputs"
    save_models: bool = True
    save_plots: bool = True
    
    @classmethod
    def from_yaml(cls, config_path: str) -> "Config":
        """Load configuration from YAML file."""
        cfg = OmegaConf.load(config_path)
        return cls(**cfg)
    
    def to_yaml(self, output_path: str) -> None:
        """Save configuration to YAML file."""
        OmegaConf.save(self.__dict__, output_path)
    
    def update(self, **kwargs: Any) -> None:
        """Update configuration with new values."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown configuration key: {key}")


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Device specification ("auto", "cpu", "cuda", "mps")
        
    Returns:
        torch.device: The selected device
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def get_config() -> Config:
    """Get the default configuration."""
    return Config()
