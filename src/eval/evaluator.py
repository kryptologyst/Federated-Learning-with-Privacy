"""Comprehensive evaluator for federated learning with privacy."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from .metrics import PrivacyMetrics, UtilityMetrics, FederatedMetrics, CalibrationMetrics


class FederatedEvaluator:
    """Comprehensive evaluator for federated learning experiments."""
    
    def __init__(
        self,
        output_dir: str = "outputs",
        save_plots: bool = True
    ):
        """Initialize federated evaluator.
        
        Args:
            output_dir: Output directory for results
            save_plots: Whether to save plots
        """
        self.output_dir = Path(output_dir)
        self.save_plots = save_plots
        
        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize metrics
        self.privacy_metrics = PrivacyMetrics()
        self.utility_metrics = UtilityMetrics()
        self.federated_metrics = FederatedMetrics()
        self.calibration_metrics = CalibrationMetrics()
        
        # Results storage
        self.results = {
            'privacy': {},
            'utility': {},
            'federated': {},
            'calibration': {}
        }
    
    def evaluate_round(
        self,
        round_num: int,
        model: torch.nn.Module,
        test_loader: DataLoader,
        privacy_spent: Optional[Tuple[float, float]] = None,
        client_metrics: Optional[Dict[int, Dict[str, float]]] = None
    ) -> Dict[str, Any]:
        """Evaluate a single federated learning round.
        
        Args:
            round_num: Round number
            model: Model to evaluate
            test_loader: Test data loader
            privacy_spent: Privacy spending (epsilon, delta)
            client_metrics: Client-specific metrics
            
        Returns:
            dict: Round evaluation results
        """
        # Evaluate model performance
        model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        total_loss = 0.0
        
        criterion = torch.nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(next(model.parameters()).device), target.to(next(model.parameters()).device)
                output = model(data)
                loss = criterion(output, target)
                total_loss += loss.item()
                
                # Get predictions and probabilities
                probabilities = torch.softmax(output, dim=1)
                predictions = torch.argmax(output, dim=1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Convert to numpy arrays
        y_pred = np.array(all_predictions)
        y_true = np.array(all_labels)
        y_prob = np.array(all_probabilities)
        
        # Calculate utility metrics
        utility_results = self.utility_metrics.update_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_prob=y_prob,
            loss=total_loss / len(test_loader)
        )
        
        # Update privacy metrics
        if privacy_spent:
            epsilon, delta = privacy_spent
            self.privacy_metrics.update_privacy_spending(epsilon, delta)
        
        # Update federated metrics
        self.federated_metrics.update_global_metrics(utility_results)
        if client_metrics:
            for client_id, metrics in client_metrics.items():
                self.federated_metrics.update_client_metrics(client_id, metrics)
        
        # Calculate calibration metrics
        if y_prob.ndim > 1 and y_prob.shape[1] > 1:
            # Multi-class case - use max probability
            y_prob_max = np.max(y_prob, axis=1)
            y_true_binary = (y_true == np.argmax(y_prob, axis=1)).astype(int)
        else:
            y_prob_max = y_prob.squeeze()
            y_true_binary = y_true
        
        calibration_results = self.calibration_metrics.calculate_calibration_error(
            y_true_binary, y_prob_max
        )
        
        # Store results
        round_results = {
            'round': round_num,
            'utility': utility_results,
            'privacy': privacy_spent,
            'calibration': calibration_results,
            'client_metrics': client_metrics
        }
        
        return round_results
    
    def evaluate_experiment(
        self,
        experiment_name: str,
        model_history: List[torch.nn.Module],
        test_loader: DataLoader,
        privacy_history: Optional[List[Tuple[float, float]]] = None,
        client_metrics_history: Optional[List[Dict[int, Dict[str, float]]]] = None
    ) -> Dict[str, Any]:
        """Evaluate entire experiment.
        
        Args:
            experiment_name: Name of the experiment
            model_history: List of models from each round
            test_loader: Test data loader
            privacy_history: Privacy spending history
            client_metrics_history: Client metrics history
            
        Returns:
            dict: Complete experiment results
        """
        print(f"Evaluating experiment: {experiment_name}")
        
        # Evaluate each round
        round_results = []
        for round_num, model in enumerate(model_history):
            privacy_spent = privacy_history[round_num] if privacy_history else None
            client_metrics = client_metrics_history[round_num] if client_metrics_history else None
            
            round_result = self.evaluate_round(
                round_num=round_num,
                model=model,
                test_loader=test_loader,
                privacy_spent=privacy_spent,
                client_metrics=client_metrics
            )
            round_results.append(round_result)
        
        # Calculate comprehensive metrics
        experiment_results = {
            'experiment_name': experiment_name,
            'round_results': round_results,
            'privacy_analysis': self.privacy_metrics.get_privacy_utility_tradeoff(),
            'utility_analysis': self.utility_metrics.get_utility_trends(),
            'federated_analysis': self.federated_metrics.get_federated_learning_metrics(),
            'summary': self._generate_summary(round_results)
        }
        
        # Save results
        if self.save_plots:
            self._save_experiment_plots(experiment_name, experiment_results)
        
        return experiment_results
    
    def _generate_summary(self, round_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate experiment summary.
        
        Args:
            round_results: Results from each round
            
        Returns:
            dict: Experiment summary
        """
        if not round_results:
            return {}
        
        # Extract metrics over time
        accuracies = [r['utility']['accuracy'] for r in round_results]
        f1_scores = [r['utility']['f1_score'] for r in round_results]
        losses = [r['utility']['loss'] for r in round_results]
        
        # Privacy metrics
        privacy_epsilons = [r['privacy'][0] for r in round_results if r['privacy']]
        
        return {
            'total_rounds': len(round_results),
            'final_accuracy': accuracies[-1],
            'best_accuracy': max(accuracies),
            'accuracy_improvement': accuracies[-1] - accuracies[0],
            'final_f1': f1_scores[-1],
            'best_f1': max(f1_scores),
            'final_loss': losses[-1],
            'best_loss': min(losses),
            'total_privacy_spent': privacy_epsilons[-1] if privacy_epsilons else 0.0,
            'convergence_round': self._find_convergence_point(accuracies)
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
    
    def _save_experiment_plots(self, experiment_name: str, results: Dict[str, Any]) -> None:
        """Save experiment plots.
        
        Args:
            experiment_name: Name of the experiment
            results: Experiment results
        """
        plots_dir = self.output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Plot accuracy over rounds
        self._plot_accuracy_over_rounds(plots_dir, experiment_name, results)
        
        # Plot privacy-utility tradeoff
        self._plot_privacy_utility_tradeoff(plots_dir, experiment_name, results)
        
        # Plot client diversity
        self._plot_client_diversity(plots_dir, experiment_name, results)
        
        # Plot calibration curve
        self._plot_calibration_curve(plots_dir, experiment_name, results)
    
    def _plot_accuracy_over_rounds(self, plots_dir: Path, experiment_name: str, results: Dict[str, Any]) -> None:
        """Plot accuracy over rounds.
        
        Args:
            plots_dir: Plots directory
            experiment_name: Experiment name
            results: Experiment results
        """
        round_results = results['round_results']
        rounds = [r['round'] for r in round_results]
        accuracies = [r['utility']['accuracy'] for r in round_results]
        f1_scores = [r['utility']['f1_score'] for r in round_results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy plot
        ax1.plot(rounds, accuracies, 'b-', label='Accuracy', linewidth=2)
        ax1.set_xlabel('Communication Round')
        ax1.set_ylabel('Accuracy')
        ax1.set_title(f'{experiment_name} - Accuracy Over Rounds')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        
        # F1 score plot
        ax2.plot(rounds, f1_scores, 'r-', label='F1 Score', linewidth=2)
        ax2.set_xlabel('Communication Round')
        ax2.set_ylabel('F1 Score')
        ax2.set_title(f'{experiment_name} - F1 Score Over Rounds')
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        plt.tight_layout()
        plt.savefig(plots_dir / f"{experiment_name}_accuracy_over_rounds.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_privacy_utility_tradeoff(self, plots_dir: Path, experiment_name: str, results: Dict[str, Any]) -> None:
        """Plot privacy-utility tradeoff.
        
        Args:
            plots_dir: Plots directory
            experiment_name: Experiment name
            results: Experiment results
        """
        round_results = results['round_results']
        
        # Extract privacy and utility metrics
        epsilons = []
        accuracies = []
        
        for r in round_results:
            if r['privacy']:
                epsilons.append(r['privacy'][0])
                accuracies.append(r['utility']['accuracy'])
        
        if not epsilons:
            return
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        ax.plot(epsilons, accuracies, 'bo-', linewidth=2, markersize=6)
        ax.set_xlabel('Privacy Budget (ε)')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'{experiment_name} - Privacy-Utility Tradeoff')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f"{experiment_name}_privacy_utility_tradeoff.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_client_diversity(self, plots_dir: Path, experiment_name: str, results: Dict[str, Any]) -> None:
        """Plot client diversity metrics.
        
        Args:
            plots_dir: Plots directory
            experiment_name: Experiment name
            results: Experiment results
        """
        round_results = results['round_results']
        
        # Extract client metrics
        client_accuracies = {}
        rounds = []
        
        for r in round_results:
            if r['client_metrics']:
                rounds.append(r['round'])
                for client_id, metrics in r['client_metrics'].items():
                    if client_id not in client_accuracies:
                        client_accuracies[client_id] = []
                    client_accuracies[client_id].append(metrics.get('accuracy', 0.0))
        
        if not client_accuracies:
            return
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))
        
        # Plot accuracy for each client
        for client_id, accuracies in client_accuracies.items():
            ax.plot(rounds, accuracies, label=f'Client {client_id}', alpha=0.7)
        
        ax.set_xlabel('Communication Round')
        ax.set_ylabel('Accuracy')
        ax.set_title(f'{experiment_name} - Client Diversity')
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig(plots_dir / f"{experiment_name}_client_diversity.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_calibration_curve(self, plots_dir: Path, experiment_name: str, results: Dict[str, Any]) -> None:
        """Plot calibration curve.
        
        Args:
            plots_dir: Plots directory
            experiment_name: Experiment name
            results: Experiment results
        """
        # Get the last round's calibration results
        last_round = results['round_results'][-1]
        calibration = last_round.get('calibration', {})
        
        if 'calibration_curve' not in calibration:
            return
        
        curve_data = calibration['calibration_curve']
        fraction_of_positives = curve_data['fraction_of_positives']
        mean_predicted_value = curve_data['mean_predicted_value']
        
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        
        ax.plot(mean_predicted_value, fraction_of_positives, "s-", label="Model", markersize=8)
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.set_title(f'{experiment_name} - Calibration Curve')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(plots_dir / f"{experiment_name}_calibration_curve.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def generate_report(self, experiment_name: str, results: Dict[str, Any]) -> str:
        """Generate text report of experiment results.
        
        Args:
            experiment_name: Name of the experiment
            results: Experiment results
            
        Returns:
            str: Text report
        """
        summary = results['summary']
        privacy_analysis = results['privacy_analysis']
        utility_analysis = results['utility_analysis']
        federated_analysis = results['federated_analysis']
        
        report = f"""
# Experiment Report: {experiment_name}

## Summary
- Total Rounds: {summary.get('total_rounds', 0)}
- Final Accuracy: {summary.get('final_accuracy', 0):.4f}
- Best Accuracy: {summary.get('best_accuracy', 0):.4f}
- Accuracy Improvement: {summary.get('accuracy_improvement', 0):.4f}
- Convergence Round: {summary.get('convergence_round', 0)}
- Total Privacy Spent: {summary.get('total_privacy_spent', 0):.4f}

## Privacy Analysis
- Total Epsilon: {privacy_analysis.get('total_epsilon', 0):.4f}
- Total Delta: {privacy_analysis.get('total_delta', 0):.4f}
- Privacy Budget Remaining: {privacy_analysis.get('privacy_budget_remaining', 0):.4f}
- Privacy Efficiency: {privacy_analysis.get('privacy_efficiency', 0):.4f}

## Utility Analysis
- Final Accuracy: {utility_analysis.get('final_accuracy', 0):.4f}
- Best Accuracy: {utility_analysis.get('best_accuracy', 0):.4f}
- Accuracy Improvement: {utility_analysis.get('accuracy_improvement', 0):.4f}
- Accuracy Std: {utility_analysis.get('accuracy_std', 0):.4f}
- Final F1: {utility_analysis.get('final_f1', 0):.4f}
- Best F1: {utility_analysis.get('best_f1', 0):.4f}

## Federated Learning Analysis
- Active Clients: {federated_analysis.get('active_clients', 0)}
- Accuracy Variance: {federated_analysis.get('accuracy_variance', 0):.4f}
- Accuracy Range: {federated_analysis.get('accuracy_range', 0):.4f}
- Total Communication Rounds: {federated_analysis.get('total_rounds', 0)}
- Communication Efficiency: {federated_analysis.get('communication_efficiency', 0):.4f}
"""
        
        return report
