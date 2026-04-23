# Federated Learning with Privacy

A research and educational project demonstrating federated learning with privacy-preserving techniques including differential privacy, secure aggregation, and privacy accounting.

## Disclaimer

**This project is for research and educational purposes only. It is not intended for production use or real-world deployment. Results may be inaccurate and should not be used for decision-making in real scenarios.**

## Features

- **Federated Learning Algorithms**: FedAvg, FedProx, FedNova
- **Privacy-Preserving Techniques**: Differential Privacy (DP-SGD), Privacy Accounting
- **Synthetic Data Generation**: IID and Non-IID data distributions
- **Comprehensive Evaluation**: Privacy-utility tradeoff analysis, client diversity metrics
- **Interactive Demo**: Streamlit-based visualization and experimentation
- **Modern Stack**: PyTorch 2.x, Opacus, scikit-learn, with type hints and documentation

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/kryptologyst/Federated-Learning-with-Privacy.git
cd Federated-Learning-with-Privacy

# Install dependencies
pip install -e .

# Install development dependencies (optional)
pip install -e ".[dev]"
```

### Run the Demo

```bash
# Launch Streamlit demo
streamlit run demo/streamlit_demo.py
```

### Run Training

```bash
# Train with default configuration
python scripts/train.py

# Train with custom configuration
python scripts/train.py --config configs/default.yaml --experiment my_experiment
```

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data generation and preprocessing
│   ├── models/            # Neural networks and federated learning
│   ├── eval/              # Evaluation metrics and tools
│   ├── viz/               # Visualization and demos
│   └── utils/             # Utilities and configuration
├── configs/               # Configuration files
├── scripts/               # Training and evaluation scripts
├── demo/                  # Interactive demos
├── tests/                 # Unit tests
├── assets/                # Generated plots and models
└── data/                  # Data storage
```

## Configuration

The project uses YAML configuration files. Key parameters include:

- **Experiment Settings**: Number of clients, samples per client, communication rounds
- **Model Settings**: Architecture, learning rate, regularization
- **Privacy Settings**: Epsilon, delta, noise multiplier, gradient clipping
- **Federated Learning**: Aggregation method, client participation, non-IID parameters

## Privacy Features

### Differential Privacy
- DP-SGD implementation with Opacus
- Privacy accounting with RDP (Renyi Differential Privacy)
- Configurable privacy budget (ε, δ)
- Gradient clipping and noise addition

### Privacy Metrics
- Privacy-utility tradeoff analysis
- Membership inference attack risk assessment
- Privacy budget consumption tracking
- Calibration error measurement

## Evaluation

The project provides comprehensive evaluation including:

- **Utility Metrics**: Accuracy, F1-score, AUC, loss trends
- **Privacy Metrics**: Epsilon consumption, privacy efficiency
- **Federated Metrics**: Client diversity, communication efficiency
- **Calibration**: Model calibration error and reliability

## Data Generation

Synthetic datasets are generated for experimentation:

- **IID Data**: Randomly distributed across clients
- **Non-IID Data**: Dirichlet distribution for class imbalance
- **Quantity Skew**: Different number of samples per client
- **Feature Skew**: Different feature distributions

## Models

Supported model architectures:

- **MLP**: Multi-layer perceptron with configurable hidden layers
- **CNN**: Convolutional neural network for image data
- **ResNet**: Residual network for complex patterns
- **Simple**: Basic binary classifier

## Federated Learning Algorithms

- **FedAvg**: Federated Averaging with weighted aggregation
- **FedProx**: Proximal term for non-IID data
- **FedNova**: Normalized averaging for better convergence

## Usage Examples

### Basic Training

```python
from src.data.synthetic import SyntheticDataGenerator
from src.models.federated import FedAvgTrainer
from src.models.neural_networks import create_model

# Generate data
generator = SyntheticDataGenerator(seed=42)
client_data = generator.generate_federated_data(n_clients=10, samples_per_client=100)

# Create model and trainer
model = create_model("mlp", input_dim=10, num_classes=2)
trainer = FedAvgTrainer(model, device="cpu")

# Train federated model
for round_num in range(50):
    # Train on clients and aggregate
    pass
```

### Privacy-Preserving Training

```python
from src.models.privacy import DPTrainer
from src.utils.privacy import PrivacyAccountant

# Create DP trainer
dp_trainer = DPTrainer(
    model=model,
    device="cpu",
    epsilon=1.0,
    delta=1e-5,
    max_grad_norm=1.0
)

# Track privacy spending
accountant = PrivacyAccountant(delta=1e-5)
```

## Contributing

This is a research project. For contributions:

1. Fork the repository
2. Create a feature branch
3. Make changes with proper type hints and documentation
4. Add tests for new functionality
5. Submit a pull request

## License

MIT License - see LICENSE file for details.

## Citation

If you use this project in your research, please cite:

```bibtex
@software{federated_learning_privacy,
  title={Federated Learning with Privacy},
  author={Kryptologyst},
  year={2026},
  url={https://github.com/kryptologyst/Federated-Learning-with-Privacy}
}
```

## Contact

For questions or issues, please open an issue on GitHub or contact the research team.

## Acknowledgments

- Opacus team for differential privacy tools
- PyTorch team for the deep learning framework
- Streamlit team for the interactive demo framework
# Federated-Learning-with-Privacy
