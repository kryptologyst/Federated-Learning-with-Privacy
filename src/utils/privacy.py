"""Privacy utilities for federated learning."""

import re
import hashlib
from typing import Any, Dict, List, Optional, Union
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier


class PrivacyAccountant:
    """Privacy accountant for tracking differential privacy guarantees."""
    
    def __init__(self, delta: float = 1e-5):
        """Initialize privacy accountant.
        
        Args:
            delta: Privacy parameter delta
        """
        self.delta = delta
        self.accountant = RDPAccountant()
        self.epsilon = 0.0
        
    def step(self, noise_multiplier: float, sample_rate: float) -> None:
        """Record a privacy step.
        
        Args:
            noise_multiplier: Noise multiplier for DP-SGD
            sample_rate: Sampling rate for the step
        """
        self.accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
        self.epsilon = self.accountant.get_privacy_spent(delta=self.delta)[0]
    
    def get_privacy_spent(self) -> tuple[float, float]:
        """Get current privacy spending.
        
        Returns:
            tuple: (epsilon, delta) privacy parameters
        """
        return self.accountant.get_privacy_spent(delta=self.delta)
    
    def get_noise_multiplier(
        self, 
        target_epsilon: float, 
        target_delta: float, 
        sample_rate: float, 
        epochs: int
    ) -> float:
        """Calculate required noise multiplier for target privacy budget.
        
        Args:
            target_epsilon: Target epsilon
            target_delta: Target delta
            sample_rate: Sampling rate
            epochs: Number of epochs
            
        Returns:
            float: Required noise multiplier
        """
        return get_noise_multiplier(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            sample_rate=sample_rate,
            epochs=epochs
        )


def sanitize_output(data: Any) -> Any:
    """Sanitize output to remove potential PII.
    
    Args:
        data: Data to sanitize
        
    Returns:
        Any: Sanitized data
    """
    if isinstance(data, str):
        return _sanitize_string(data)
    elif isinstance(data, dict):
        return {k: sanitize_output(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_output(item) for item in data]
    else:
        return data


def _sanitize_string(text: str) -> str:
    """Sanitize a string to remove potential PII.
    
    Args:
        text: String to sanitize
        
    Returns:
        str: Sanitized string
    """
    # Hash IP addresses
    ip_pattern = r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'
    text = re.sub(ip_pattern, lambda m: f"IP_{hashlib.md5(m.group().encode()).hexdigest()[:8]}", text)
    
    # Hash email addresses
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    text = re.sub(email_pattern, lambda m: f"EMAIL_{hashlib.md5(m.group().encode()).hexdigest()[:8]}", text)
    
    # Hash usernames (simple heuristic)
    username_pattern = r'\b[a-zA-Z][a-zA-Z0-9_]{2,}\b'
    text = re.sub(username_pattern, lambda m: f"USER_{hashlib.md5(m.group().encode()).hexdigest()[:8]}", text)
    
    return text


def calculate_privacy_budget(
    epsilon: float, 
    delta: float, 
    num_queries: int
) -> Dict[str, float]:
    """Calculate privacy budget for multiple queries.
    
    Args:
        epsilon: Privacy parameter epsilon
        delta: Privacy parameter delta
        num_queries: Number of queries
        
    Returns:
        dict: Privacy budget information
    """
    # Simple composition (not optimal, but conservative)
    composed_epsilon = epsilon * num_queries
    composed_delta = delta * num_queries
    
    return {
        'epsilon': composed_epsilon,
        'delta': composed_delta,
        'num_queries': num_queries,
        'per_query_epsilon': epsilon,
        'per_query_delta': delta
    }
