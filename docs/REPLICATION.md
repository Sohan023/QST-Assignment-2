# Replication Guide

## 1. Environment Setup

Ensure you have Python 3.8+ installed. Install the required dependencies:

```bash
pip install torch numpy scipy tqdm
```

## 2. Dataset Generation

Generate the synthetic dataset (Train, Validation, and Bell State Test set). This script uses `numpy` random generators to create random mixed states and simulates Pauli measurements.

```bash
python src/generate_dataset.py
```

*   **Outputs**:
    *   `data/train_data.pkl` (5000 samples)
    *   `data/val_data.pkl` (1000 samples)
    *   `data/bell_test_data.pkl` (4 Bell states)

## 3. Training & Evaluation

Run the training script to train the `CholeskyQST` model. This script trains for 10 epochs and automatically evaluates the model on the held-out Bell state test set.

```bash
python src/train.py
```

*   **Outputs**:
    *   `outputs/model.pt`: Saved PyTorch model weights.
    *   **Console Output**: Reports Mean Fidelity, Trace Distance, and Inference Latency.

## 4. Expected Results
*   **Fidelity**: > 0.99 for Bell states.
*   **Trace Distance**: < 0.05.
*   **Inference Latency**: < 1ms per sample on CPU.
