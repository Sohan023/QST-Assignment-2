# Model Working: CholeskyQST (Track 2)

## 1. Mathematical Logic
The core challenge in Quantum State Tomography (QST) is predicting a density matrix $\rho$ that satisfies three physical constraints:
1.  **Hermitian**: $\rho = \rho^\dagger$
2.  **Positive Semi-Definite (PSD)**: $v^\dagger \rho v \ge 0 \forall v$
3.  **Unit Trace**: $\text{Tr}(\rho) = 1$

Directly predicting the entries of $\rho$ using a neural network often violates these constraints. To address this, we use the **Cholesky Decomposition** parameterization.

### Cholesky Parameterization
Any PSD matrix $\rho_{unnormalized}$ can be written as:
$$ \rho_{unnormalized} = L L^\dagger $$
where $L$ is a lower triangular matrix with complex entries.

Our model predicts the elements of $L$. For a 2-qubit system ($d=4$), $L$ has 10 complex non-zero entries (4 diagonal + 6 off-diagonal), requiring $10 \times 2 = 20$ real output parameters.

### Normalization
To ensure unit trace, we normalize the output:
$$ \rho = \frac{L L^\dagger}{\text{Tr}(L L^\dagger)} $$

This construction guarantees that the output $\rho$ is always a valid physical quantum state by design.

## 2. Architecture (MLP)
We use a lightweight Multi-Layer Perceptron (MLP) suitable for hardware deployment (Track 2).

*   **Input**: 36 real values (Measurement probabilities for 9 Pauli bases $\times$ 4 outcomes).
*   **Hidden Layers**: Two layers of 64 units with ReLU activation.
*   **Output**: 20 real values (representing the real and imaginary parts of $L$).

### Forward Pass Logic:
1.  `Input (36)` $\rightarrow$ `Linear(64)` $\rightarrow$ `ReLU`
2.  `Linear(64)` $\rightarrow$ `ReLU`
3.  `Linear(20)` $\rightarrow$ `Output`
4.  **Reconstruction**:
    *   Map 20 outputs to the triangular indices of $L$.
    *   Compute $\rho = L L^\dagger$.
    *   Normalize trace.

## 3. Hardware Alignment (Track 2)
This architecture is chosen for its simplicity, making it ideal for **FPGA deployment** (e.g., using Vitis HLS).
-   **Matrix Multiplication**: The reconstruction $L L^\dagger$ involves standard MAC (Multiply-Accumulate) operations.
-   **No specialized ops**: Uses standard Linear layers and element-wise ops, which are easily synthesizable.
