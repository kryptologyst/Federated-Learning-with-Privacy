"""Deterministic seeding utilities for reproducible experiments."""

import random
import numpy as np
import torch
from typing import Optional


def set_deterministic_seeds(seed: int = 42) -> None:
    """Set deterministic seeds for reproducible experiments.
    
    Args:
        seed: Random seed value
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # PyTorch deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set environment variables for additional determinism
    import os
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def get_random_state() -> dict:
    """Get current random state for all libraries.
    
    Returns:
        dict: Dictionary containing random states
    """
    return {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def set_random_state(state: dict) -> None:
    """Set random state for all libraries.
    
    Args:
        state: Dictionary containing random states
    """
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if torch.cuda.is_available() and state['torch_cuda'] is not None:
        torch.cuda.set_rng_state(state['torch_cuda'])
