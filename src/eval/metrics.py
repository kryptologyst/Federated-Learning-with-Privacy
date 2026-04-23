"""Evaluation metrics for federated learning with privacy."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt


class PrivacyMetrics:
    """Privacy-related metrics for federated learning."""
    
    def __init__(self, delta: float = 1e-5):
        """Initialize privacy metrics.
        
        Args:
            delta: Privacy parameter delta
        """
        self.delta = delta
        self.epsilon_history = []
        self.delta_history = []
    
    def update_privacy_spending(self, epsilon: float, delta: float) -> None:
        """Update privacy spending.
        
        Args:
            epsilon: Privacy parameter epsilon
            delta: Privacy parameter delta
        """
        self.epsilon_history.append(epsilon)
        self.delta_history.append(delta)
    
    def get_current_privacy_spending(self) -> Tuple[float, float]:
        """Get current privacy spending.
        
        Returns:
            tuple: (epsilon, delta) privacy parameters
        """
        if not self.epsilon_history:
            return 0.0, self.delta
        
        return self.epsilon_history[-1], self.delta_history[-1]
    
    def get_privacy_utility_tradeoff(self) -> Dict[str, Any]:
        """Get privacy-utility tradeoff analysis.
        
        Returns:
            dict: Privacy-utility tradeoff metrics
        """
        if not self.epsilon_history:
            return {}
        
        return {
            'total_epsilon': self.epsilon_history[-1],
            'total_delta': self.delta_history[-1],
            'epsilon_per_round': np.mean(np.diff([0] + self.epsilon_history)),
            'privacy_budget_remaining': max(0, 10.0 - self.epsilon_history[-1]),  # Assuming budget of 10
            'privacy_efficiency': len(self.epsilon_history) / max(1, self.epsilon_history[-1])
        }
    
    def calculate_membership_inference_risk(
        self,
        model_outputs: torch.Tensor,
        true_labels: torch.Tensor,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """Calculate membership inference attack risk.
        
        Args:
            model_outputs: Model predictions
            true_labels: True labels
            threshold: Threshold for membership inference
            
        Returns:
            dict: Membership inference risk metrics
        """
        # Convert to probabilities if needed
        if model_outputs.dim() > 1 and model_outputs.size(1) > 1:
            probs = torch.softmax(model_outputs, dim=1)
            max_probs = torch.max(probs, dim=1)[0]
        else:
            max_probs = torch.sigmoid(model_outputs).squeeze()
        
        # Simple membership inference based on confidence
        membership_scores = max_probs.cpu().numpy()
        
        # Calculate risk metrics
        high_confidence_ratio = np.mean(membership_scores > threshold)
        avg_confidence = np.mean(membership_scores)
        confidence_std = np.std(membership_scores)
        
        return {
            'high_confidence_ratio': high_confidence_ratio,
            'average_confidence': avg_confidence,
            'confidence_std': confidence_std,
            'membership_risk_score': high_confidence_ratio * avg_confidence
        }


class UtilityMetrics:
    """Utility-related metrics for federated learning."""
    
    def __init__(self):
        """Initialize utility metrics."""
        self.accuracy_history = []
        self.loss_history = []
        self.f1_history = []
        self.auc_history = []
    
    def update_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        loss: Optional[float] = None
    ) -> Dict[str, float]:
        """Update utility metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities
            loss: Loss value
            
        Returns:
            dict: Updated metrics
        """
        # Calculate metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        # Add AUC if probabilities are available
        if y_prob is not None:
            try:
                if y_prob.ndim > 1 and y_prob.shape[1] > 1:
                    # Multi-class case
                    auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='weighted')
                else:
                    # Binary case
                    auc = roc_auc_score(y_true, y_prob)
                metrics['auc'] = auc
                self.auc_history.append(auc)
            except ValueError:
                metrics['auc'] = 0.0
        
        # Add loss if available
        if loss is not None:
            metrics['loss'] = loss
            self.loss_history.append(loss)
        
        # Update history
        self.accuracy_history.append(accuracy)
        self.f1_history.append(f1)
        
        return metrics
    
    def get_utility_trends(self) -> Dict[str, Any]:
        """Get utility trends over time.
        
        Returns:
            dict: Utility trend metrics
        """
        if not self.accuracy_history:
            return {}
        
        return {
            'final_accuracy': self.accuracy_history[-1],
            'best_accuracy': max(self.accuracy_history),
            'accuracy_improvement': self.accuracy_history[-1] - self.accuracy_history[0] if len(self.accuracy_history) > 1 else 0,
            'accuracy_std': np.std(self.accuracy_history),
            'final_f1': self.f1_history[-1],
            'best_f1': max(self.f1_history),
            'f1_improvement': self.f1_history[-1] - self.f1_history[0] if len(self.f1_history) > 1 else 0,
            'convergence_round': self._find_convergence_point(self.accuracy_history)
        }
    
    def _find_convergence_point(self, history: List[float], window: int = 5, threshold: float = 0.01) -> int:
        """Find convergence point in metric history.
        
        Args:
            history: Metric history
            window: Window size for convergence detection
            threshold: Convergence threshold
            
        Returns:
            int: Convergence round
        """
        if len(history) < window:
            return len(history)
        
        for i in range(window, len(history)):
            recent_values = history[i-window:i]
            if np.std(recent_values) < threshold:
                return i
        
        return len(history)


class FederatedMetrics:
    """Federated learning specific metrics."""
    
    def __init__(self):
        """Initialize federated metrics."""
        self.client_metrics = {}
        self.global_metrics = {}
        self.communication_rounds = 0
        self.total_communication_cost = 0
    
    def update_client_metrics(
        self,
        client_id: int,
        metrics: Dict[str, float]
    ) -> None:
        """Update metrics for a specific client.
        
        Args:
            client_id: Client identifier
            metrics: Client metrics
        """
        if client_id not in self.client_metrics:
            self.client_metrics[client_id] = []
        
        self.client_metrics[client_id].append(metrics)
    
    def update_global_metrics(self, metrics: Dict[str, float]) -> None:
        """Update global metrics.
        
        Args:
            metrics: Global metrics
        """
        self.global_metrics[self.communication_rounds] = metrics
    
    def increment_communication_round(self, cost: float = 0.0) -> None:
        """Increment communication round.
        
        Args:
            cost: Communication cost for this round
        """
        self.communication_rounds += 1
        self.total_communication_cost += cost
    
    def get_client_diversity_metrics(self) -> Dict[str, Any]:
        """Get client diversity metrics.
        
        Returns:
            dict: Client diversity metrics
        """
        if not self.client_metrics:
            return {}
        
        # Calculate accuracy variance across clients
        client_accuracies = []
        for client_id, history in self.client_metrics.items():
            if history:
                client_accuracies.append(history[-1].get('accuracy', 0.0))
        
        if not client_accuracies:
            return {}
        
        return {
            'accuracy_variance': np.var(client_accuracies),
            'accuracy_std': np.std(client_accuracies),
            'min_client_accuracy': min(client_accuracies),
            'max_client_accuracy': max(client_accuracies),
            'accuracy_range': max(client_accuracies) - min(client_accuracies),
            'active_clients': len(client_accuracies)
        }
    
    def get_communication_efficiency(self) -> Dict[str, Any]:
        """Get communication efficiency metrics.
        
        Returns:
            dict: Communication efficiency metrics
        """
        return {
            'total_rounds': self.communication_rounds,
            'total_communication_cost': self.total_communication_cost,
            'avg_cost_per_round': self.total_communication_cost / max(1, self.communication_rounds),
            'communication_efficiency': len(self.global_metrics) / max(1, self.communication_rounds)
        }
    
    def get_federated_learning_metrics(self) -> Dict[str, Any]:
        """Get comprehensive federated learning metrics.
        
        Returns:
            dict: Comprehensive federated learning metrics
        """
        metrics = {}
        
        # Add client diversity metrics
        metrics.update(self.get_client_diversity_metrics())
        
        # Add communication efficiency metrics
        metrics.update(self.get_communication_efficiency())
        
        # Add global performance trends
        if self.global_metrics:
            global_accuracies = [m.get('accuracy', 0.0) for m in self.global_metrics.values()]
            metrics.update({
                'global_accuracy_trend': global_accuracies,
                'final_global_accuracy': global_accuracies[-1] if global_accuracies else 0.0,
                'best_global_accuracy': max(global_accuracies) if global_accuracies else 0.0
            })
        
        return metrics


class CalibrationMetrics:
    """Model calibration metrics."""
    
    def __init__(self):
        """Initialize calibration metrics."""
        pass
    
    def calculate_calibration_error(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10
    ) -> Dict[str, float]:
        """Calculate calibration error.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            n_bins: Number of bins for calibration curve
            
        Returns:
            dict: Calibration metrics
        """
        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins
        )
        
        # Calculate Expected Calibration Error (ECE)
        ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
        
        # Calculate Maximum Calibration Error (MCE)
        mce = np.max(np.abs(fraction_of_positives - mean_predicted_value))
        
        return {
            'ece': ece,
            'mce': mce,
            'calibration_curve': {
                'fraction_of_positives': fraction_of_positives,
                'mean_predicted_value': mean_predicted_value
            }
        }
    
    def plot_calibration_curve(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        n_bins: int = 10,
        title: str = "Calibration Curve"
    ) -> plt.Figure:
        """Plot calibration curve.
        
        Args:
            y_true: True labels
            y_prob: Predicted probabilities
            n_bins: Number of bins
            title: Plot title
            
        Returns:
            plt.Figure: Calibration curve plot
        """
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        
        # Calculate calibration curve
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_prob, n_bins=n_bins
        )
        
        # Plot calibration curve
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model")
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        return fig
