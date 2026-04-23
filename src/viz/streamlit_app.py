"""Streamlit demo for federated learning with privacy."""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Any
import pandas as pd

from ..data.synthetic import SyntheticDataGenerator, NonIIDDataGenerator
from ..data.federated import FederatedDataset
from ..models.neural_networks import create_model
from ..models.federated import FedAvgTrainer, FedProxTrainer
from ..models.privacy import DPTrainer
from ..utils.config import Config, get_device
from ..utils.seeding import set_deterministic_seeds
from ..utils.privacy import PrivacyAccountant, sanitize_output


def create_streamlit_app():
    """Create Streamlit demo application."""
    st.set_page_config(
        page_title="Federated Learning with Privacy",
        page_icon="🔒",
        layout="wide"
    )
    
    st.title("🔒 Federated Learning with Privacy")
    st.markdown("**Research and Educational Demo - Not for Production Use**")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Experiment settings
        st.subheader("Experiment Settings")
        num_clients = st.slider("Number of Clients", 2, 20, 5)
        samples_per_client = st.slider("Samples per Client", 50, 500, 100)
        num_rounds = st.slider("Communication Rounds", 5, 100, 20)
        local_epochs = st.slider("Local Epochs", 1, 10, 3)
        
        # Model settings
        st.subheader("Model Settings")
        model_type = st.selectbox("Model Type", ["mlp", "simple"])
        learning_rate = st.slider("Learning Rate", 0.001, 0.1, 0.01, 0.001)
        
        # Privacy settings
        st.subheader("Privacy Settings")
        use_privacy = st.checkbox("Enable Differential Privacy", True)
        epsilon = st.slider("Privacy Budget (ε)", 0.1, 10.0, 1.0, 0.1)
        delta = st.slider("Privacy Parameter (δ)", 1e-6, 1e-3, 1e-5, 1e-6)
        max_grad_norm = st.slider("Max Gradient Norm", 0.1, 5.0, 1.0, 0.1)
        
        # Data settings
        st.subheader("Data Settings")
        data_type = st.selectbox("Data Distribution", ["iid", "non_iid"])
        non_iid_alpha = st.slider("Non-IID Alpha", 0.1, 2.0, 0.5, 0.1)
        
        # Federated learning settings
        st.subheader("Federated Learning")
        aggregation_method = st.selectbox("Aggregation Method", ["fedavg", "fedprox"])
        client_fraction = st.slider("Client Participation", 0.1, 1.0, 1.0, 0.1)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Federated Learning Simulation")
        
        if st.button("🚀 Start Experiment", type="primary"):
            with st.spinner("Running federated learning experiment..."):
                results = run_federated_experiment(
                    num_clients=num_clients,
                    samples_per_client=samples_per_client,
                    num_rounds=num_rounds,
                    local_epochs=local_epochs,
                    model_type=model_type,
                    learning_rate=learning_rate,
                    use_privacy=use_privacy,
                    epsilon=epsilon,
                    delta=delta,
                    max_grad_norm=max_grad_norm,
                    data_type=data_type,
                    non_iid_alpha=non_iid_alpha,
                    aggregation_method=aggregation_method,
                    client_fraction=client_fraction
                )
                
                st.session_state.results = results
    
    with col2:
        st.header("Privacy Budget")
        if use_privacy:
            st.metric("Epsilon (ε)", f"{epsilon:.2f}")
            st.metric("Delta (δ)", f"{delta:.2e}")
            st.metric("Max Grad Norm", f"{max_grad_norm:.2f}")
        else:
            st.info("Differential Privacy Disabled")
    
    # Display results
    if 'results' in st.session_state:
        results = st.session_state.results
        display_results(results)
    
    # Footer
    st.markdown("---")
    st.markdown("**Disclaimer**: This is a research and educational demo. Results may be inaccurate and should not be used for production decisions.")


def run_federated_experiment(**kwargs) -> Dict[str, Any]:
    """Run federated learning experiment."""
    # Set random seeds
    set_deterministic_seeds(42)
    
    # Get device
    device = get_device("auto")
    
    # Generate data
    if kwargs['data_type'] == 'iid':
        generator = SyntheticDataGenerator(seed=42)
        client_data = generator.generate_federated_data(
            n_clients=kwargs['num_clients'],
            samples_per_client=kwargs['samples_per_client']
        )
    else:
        generator = NonIIDDataGenerator(seed=42)
        client_data = generator.generate_dirichlet_distributed_data(
            n_clients=kwargs['num_clients'],
            samples_per_client=kwargs['samples_per_client'],
            alpha=kwargs['non_iid_alpha']
        )
    
    # Create federated dataset
    federated_dataset = FederatedDataset(client_data, batch_size=32)
    
    # Create model
    model = create_model(
        model_type=kwargs['model_type'],
        input_dim=10,
        num_classes=2
    )
    
    # Create trainer
    if kwargs['aggregation_method'] == 'fedavg':
        trainer = FedAvgTrainer(model, device, kwargs['learning_rate'])
    else:
        trainer = FedProxTrainer(model, device, kwargs['learning_rate'])
    
    # Privacy accountant
    privacy_accountant = PrivacyAccountant(kwargs['delta'])
    
    # Training loop
    results = {
        'rounds': [],
        'accuracies': [],
        'losses': [],
        'privacy_spent': [],
        'client_metrics': []
    }
    
    for round_num in range(kwargs['num_rounds']):
        # Select participating clients
        num_participating = max(1, int(kwargs['num_clients'] * kwargs['client_fraction']))
        participating_clients = np.random.choice(
            kwargs['num_clients'], 
            size=num_participating, 
            replace=False
        )
        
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
                epochs=kwargs['local_epochs']
            )
            
            # Evaluate client
            client_metrics = trainer.evaluate(test_loader)
            round_client_metrics[client_id] = client_metrics
            
            client_updates.append(updated_state)
            client_weights.append(len(train_loader.dataset))
        
        # Aggregate updates
        aggregated_state = trainer.aggregate_updates(client_updates, client_weights)
        trainer.update_global_model(aggregated_state)
        
        # Evaluate global model
        global_test_loader = federated_dataset.get_global_test_loader()
        global_metrics = trainer.evaluate(global_test_loader)
        
        # Update privacy spending
        if kwargs['use_privacy']:
            privacy_accountant.step(
                noise_multiplier=1.1,
                sample_rate=kwargs['client_fraction']
            )
            epsilon_spent, delta_spent = privacy_accountant.get_privacy_spent()
        else:
            epsilon_spent, delta_spent = 0.0, 0.0
        
        # Store results
        results['rounds'].append(round_num)
        results['accuracies'].append(global_metrics['accuracy'])
        results['losses'].append(global_metrics['loss'])
        results['privacy_spent'].append(epsilon_spent)
        results['client_metrics'].append(round_client_metrics)
    
    return results


def display_results(results: Dict[str, Any]):
    """Display experiment results."""
    st.header("📊 Results")
    
    # Create tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Performance", "Privacy", "Client Analysis", "Summary"])
    
    with tab1:
        # Performance plots
        col1, col2 = st.columns(2)
        
        with col1:
            # Accuracy plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=results['rounds'],
                y=results['accuracies'],
                mode='lines+markers',
                name='Global Accuracy',
                line=dict(color='blue', width=2)
            ))
            fig.update_layout(
                title="Accuracy Over Rounds",
                xaxis_title="Communication Round",
                yaxis_title="Accuracy",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Loss plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=results['rounds'],
                y=results['losses'],
                mode='lines+markers',
                name='Global Loss',
                line=dict(color='red', width=2)
            ))
            fig.update_layout(
                title="Loss Over Rounds",
                xaxis_title="Communication Round",
                yaxis_title="Loss",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        # Privacy analysis
        if results['privacy_spent']:
            col1, col2 = st.columns(2)
            
            with col1:
                # Privacy spending plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=results['rounds'],
                    y=results['privacy_spent'],
                    mode='lines+markers',
                    name='Privacy Spent (ε)',
                    line=dict(color='green', width=2)
                ))
                fig.update_layout(
                    title="Privacy Budget Consumption",
                    xaxis_title="Communication Round",
                    yaxis_title="Epsilon (ε)",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Privacy metrics
                final_epsilon = results['privacy_spent'][-1]
                st.metric("Final Privacy Spent", f"{final_epsilon:.4f}")
                st.metric("Privacy Efficiency", f"{len(results['rounds'])/max(1, final_epsilon):.2f}")
        else:
            st.info("Differential Privacy was not enabled for this experiment.")
    
    with tab3:
        # Client analysis
        if results['client_metrics']:
            # Client accuracy heatmap
            client_accuracies = []
            for round_metrics in results['client_metrics']:
                round_accuracies = []
                for client_id in sorted(round_metrics.keys()):
                    round_accuracies.append(round_metrics[client_id]['accuracy'])
                client_accuracies.append(round_accuracies)
            
            if client_accuracies:
                df = pd.DataFrame(client_accuracies, columns=[f"Client {i}" for i in range(len(client_accuracies[0]))])
                fig = px.imshow(df.T, aspect="auto", title="Client Accuracy Over Rounds")
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        # Summary metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Final Accuracy", f"{results['accuracies'][-1]:.4f}")
            st.metric("Best Accuracy", f"{max(results['accuracies']):.4f}")
        
        with col2:
            st.metric("Final Loss", f"{results['losses'][-1]:.4f}")
            st.metric("Best Loss", f"{min(results['losses']):.4f}")
        
        with col3:
            if results['privacy_spent']:
                st.metric("Privacy Spent", f"{results['privacy_spent'][-1]:.4f}")
            st.metric("Total Rounds", len(results['rounds']))


if __name__ == "__main__":
    create_streamlit_app()
