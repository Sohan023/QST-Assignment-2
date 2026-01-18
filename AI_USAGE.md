# AI Attribution Policy

**AI Tool Used**: Google DeepMind Assistant (Antigravity)

## Usage
- **Code Generation**: Used for setting up the directory structure, generating the `quantum_utils.py` module, and implementing the machine learning training loop.
- **Documentation**: Used to draft the `docs/` content and `README.md`.
- **Debugging**: Used to verify dimension mismatches and API usage (e.g., PyTorch).

## Verification
- **Mathematical Accuracy**: The implementation of the Born rule and Fidelity metrics was verified against standard quantum mechanics textbooks.
- **Code Logic**: The Cholesky decomposition constraint ($ \rho = L L^\dagger / Tr(L L^\dagger) $) was manually checked to ensure it guarantees positivity and unit trace.
- **Test Runs**: The model was tested on known Bell states to confirm high fidelity (>0.99) reconstruction.
