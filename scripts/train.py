#!/usr/bin/env python3
"""Training script for federated learning with privacy."""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.synthetic import SyntheticDataGenerator, NonIIDDataGenerator
from src.data.federated import FederatedDataset
from src.models.neural_networks import create_model
from src.models.federated import FedAvgTrainer, FedProxTrainer
from src.models.privacy import DPTrainer
from src.eval.evaluator import FederatedEvaluator
from src.utils.config import Config, get_device
from src.utils.seeding import set_deterministic_seeds
from src.utils.logging import setup_logging
from src.utils.privacy import PrivacyAccountant


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train federated learning model with privacy")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Config file path")
    parser.add_argument("--output", type=str, default="outputs", help="Output directory")
    parser.add_argument("--experiment", type=str, default="federated_experiment", help="Experiment name")
    
    args = parser.parse_args()
    
    # Load configuration
    config = Config.from_yaml(args.config)
    config.output_dir = args.output
    config.experiment_name = args.experiment
    
    # Setup logging
    logger = setup_logging(
        log_level=config.log_level,
        log_file=Path(config.output_dir) / "training.log",
        experiment_name=config.experiment_name
    )
    
    logger.info(f"Starting experiment: {config.experiment_name}")
    logger.info(f"Configuration: {config.__dict__}")
    
    # Set random seeds
    set_deterministic_seeds(config.seed)
    
    # Get device
    device = get_device(config.device)
    logger.info(f"Using device: {device}")
    
    # Generate data
    logger.info("Generating synthetic data...")
    if config.non_iid_alpha < 1.0:
        generator = NonIIDDataGenerator(seed=config.seed)
        client_data = generator.generate_dirichlet_distributed_data(
            n_clients=config.num_clients,
            samples_per_client=config.samples_per_client,
            n_features=config.input_dim,
            n_classes=config.num_classes,
            alpha=config.non_iid_alpha
        )
    else:
        generator = SyntheticDataGenerator(seed=config.seed)
        client_data = generator.generate_federated_data(
            n_clients=config.num_clients,
            samples_per_client=config.samples_per_client,
            n_features=config.input_dim,
            n_classes=config.num_classes
        )
    
    # Create federated dataset
    federated_dataset = FederatedDataset(client_data, batch_size=config.batch_size)
    logger.info(f"Created federated dataset with {len(federated_dataset)} clients")
    
    # Create model
    model = create_model(
        model_type=config.model_type,
        input_dim=config.input_dim,
        num_classes=config.num_classes,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout
    )
    logger.info(f"Created model: {config.model_type}")
    
    # Create trainer
    if config.aggregation_method == "fedavg":
        trainer = FedAvgTrainer(model, device, config.learning_rate, config.weight_decay)
    elif config.aggregation_method == "fedprox":
        trainer = FedProxTrainer(model, device, config.learning_rate, config.weight_decay, config.mu)
    else:
        raise ValueError(f"Unknown aggregation method: {config.aggregation_method}")
    
    logger.info(f"Created trainer: {config.aggregation_method}")
    
    # Privacy accountant
    privacy_accountant = PrivacyAccountant(config.delta)
    
    # Evaluator
    evaluator = FederatedEvaluator(config.output_dir, config.save_plots)
    
    # Training loop
    logger.info("Starting federated training...")
    model_history = []
    privacy_history = []
    client_metrics_history = []
    
    for round_num in range(config.num_rounds):
        logger.info(f"Round {round_num + 1}/{config.num_rounds}")
        
        # Select participating clients
        num_participating = max(1, int(config.num_clients * config.client_fraction))
        participating_clients = list(range(num_participating))
        
        # Train on participating clients
        client_updates = []
        client_weights = []
        round_client_metrics = {}
        
        for client_id in participating_clients:
            train_loader = federated_dataset.get_client_loader(client_id, 'train')
            test_loader = federated_dataset.get_client_loader(client_id, 'test')
            
            # Train client
            updated_state = trainer.train_client(
                client_id=client_id,
                train_loader=train_loader,
                epochs=config.local_epochs
            )
            
            # Evaluate client
            client_metrics = trainer.evaluate(test_loader)
            round_client_metrics[client_id] = client_metrics
            
            client_updates.append(updated_state)
            client_weights.append(len(train_loader.dataset))
        
        # Aggregate updates
        aggregated_state = trainer.aggregate_updates(client_updates, client_weights)
        trainer.update_global_model(aggregated_state)
        
        # Update privacy spending
        if config.use_differential_privacy:
            privacy_accountant.step(
                noise_multiplier=config.noise_multiplier,
                sample_rate=config.client_fraction
            )
            epsilon_spent, delta_spent = privacy_accountant.get_privacy_spent()
        else:
            epsilon_spent, delta_spent = 0.0, 0.0
        
        # Store history
        model_history.append(copy.deepcopy(model))
        privacy_history.append((epsilon_spent, delta_spent))
        client_metrics_history.append(round_client_metrics)
        
        # Log progress
        if round_num % config.eval_frequency == 0:
            global_test_loader = federated_dataset.get_global_test_loader()
            global_metrics = trainer.evaluate(global_test_loader)
            logger.info(f"Round {round_num}: Accuracy={global_metrics['accuracy']:.4f}, "
                       f"Loss={global_metrics['loss']:.4f}, Privacy={epsilon_spent:.4f}")
    
    # Final evaluation
    logger.info("Running final evaluation...")
    global_test_loader = federated_dataset.get_global_test_loader()
    final_metrics = trainer.evaluate(global_test_loader)
    logger.info(f"Final metrics: {final_metrics}")
    
    # Comprehensive evaluation
    experiment_results = evaluator.evaluate_experiment(
        experiment_name=config.experiment_name,
        model_history=model_history,
        test_loader=global_test_loader,
        privacy_history=privacy_history,
        client_metrics_history=client_metrics_history
    )
    
    # Generate report
    report = evaluator.generate_report(config.experiment_name, experiment_results)
    
    # Save report
    report_path = Path(config.output_dir) / f"{config.experiment_name}_report.md"
    with open(report_path, 'w') as f:
        f.write(report)
    
    logger.info(f"Experiment completed. Report saved to: {report_path}")
    logger.info("Training finished successfully!")


if __name__ == "__main__":
    main()
