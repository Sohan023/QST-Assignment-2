# Assignment 2: Quantum State Tomography (Track 2)

**Track Selection**: Track 2 (Hardware-Centric) - Quantized MLP

This repository contains the implementation of a Neural Network-based Quantum State Tomography (QST) model that reconstructs density matrices while enforcing physical constraints (Hermitian, PSD, Unit Trace) via Cholesky parameterization.

## 📂 Structure
- `src/`: Source code (`model.py`, `train.py`, `quantum_utils.py`, `generate_dataset.py`)
- `outputs/`: Trained model weights (`model.pt`)
- `docs/`:
    - [Model Working](docs/MODEL_WORKING.md): Explanation of the architecture.
    - [Replication Guide](docs/REPLICATION.md): Steps to reproduce results.

## 🚀 Key Results
- **Mean Fidelity**: > 0.99
- **Inference Latency**: ~0.5ms
- **Physics**: Guaranteed valid density matrices by design.
