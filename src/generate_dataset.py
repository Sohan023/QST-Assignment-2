
import numpy as np
import pickle
import os
from tqdm import tqdm
from quantum_utils import generate_random_density_matrix, build_two_qubit_projectors, run_measurements, get_bell_states

def generate_dataset(num_samples: int, save_path: str, shots: int = 2000):
    print(f"Generating {num_samples} samples...")
    
    # 1. Setup Measurement Operators
    # We use all combinations of Pauli X, Y, Z for 2 qubits -> 9 bases using current quantum_utils
    ops = build_two_qubit_projectors()
    bases = list(ops.keys())
    
    data = []
    
    for _ in tqdm(range(num_samples)):
        # Generate random state
        rho = generate_random_density_matrix(dim=4) # 2 qubits -> dim 4
        
        # Simulate measurements
        meas_results = run_measurements(rho, ops, shots=shots)
        
        # Flatten measurement probabilities as input features
        # Order is important and must be consistent
        features = []
        for b in bases:
            # Each basis has 4 outcomes (00, 01, 10, 11)
            # We use probabilities (normalized counts)
            features.extend(meas_results[b]["probabilities"])
            
        data.append({
            "features": np.array(features, dtype=np.float32),
            "target": rho.astype(np.complex64)
        })
        
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved dataset to {save_path}")

def generate_bell_test_set(save_path: str, shots: int = 2000):
    print("Generating Bell state test set...")
    ops = build_two_qubit_projectors()
    bases = list(ops.keys())
    
    bell_states = get_bell_states()
    data = []
    
    for name, rho in bell_states.items():
        meas_results = run_measurements(rho, ops, shots=shots)
        features = []
        for b in bases:
            features.extend(meas_results[b]["probabilities"])
            
        data.append({
            "label": name, # Extra field for analysis
            "features": np.array(features, dtype=np.float32),
            "target": rho.astype(np.complex64)
        })
        
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved Bell test set to {save_path}")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    
    # Train set
    generate_dataset(num_samples=5000, save_path="data/train_data.pkl")
    
    # Validation set
    generate_dataset(num_samples=1000, save_path="data/val_data.pkl")
    
    # Test set (Bell states)
    generate_bell_test_set(save_path="data/bell_test_data.pkl")
