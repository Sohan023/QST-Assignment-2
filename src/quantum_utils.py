import numpy as np
from typing import List, Dict

ID = np.identity(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]], dtype=complex)

CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
], dtype=complex)

PAULIS = {
    "I": ID,
    "X": X,
    "Y": Y,
    "Z": Z
}


def kron_chain(matrices: List[np.ndarray]) -> np.ndarray:
    result = matrices[0]
    for mat in matrices[1:]:
        result = np.kron(result, mat)
    return result


def is_positive_semidefinite(matrix: np.ndarray, tol: float = 1e-10) -> bool:
    eigenvalues = np.linalg.eigvals(matrix)
    return np.all(eigenvalues >= -tol)


def make_density(state: np.ndarray) -> np.ndarray:
    return np.outer(state, state.conjugate())


def generate_random_density_matrix(dim: int) -> np.ndarray:
    ginibre = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    rho = ginibre @ ginibre.conj().T
    rho = rho / np.trace(rho)
    return rho


def get_bell_states() -> Dict[str, np.ndarray]:
    ket00 = np.array([1, 0, 0, 0], dtype=complex)

    circuits = {
        "phi_plus":  [kron_chain([H, ID]), CNOT],
        "phi_minus": [kron_chain([H, ID]), CNOT, kron_chain([Z, ID])],
        "psi_plus":  [kron_chain([H, ID]), CNOT, kron_chain([X, ID])],
        "psi_minus": [kron_chain([H, ID]), CNOT, kron_chain([X, ID]), kron_chain([Z, ID])]
    }

    states = {}
    for name, gates in circuits.items():
        psi = ket00.copy()
        for gate in gates:
            psi = gate @ psi
        states[name] = np.outer(psi, psi.conjugate())

    return states


def build_two_qubit_projectors() -> Dict[str, List[np.ndarray]]:
    local_paulis = {"X": X, "Y": Y, "Z": Z}
    projectors = {}

    for a_label, a_op in local_paulis.items():
        for b_label, b_op in local_paulis.items():
            basis = a_label + b_label

            _, eig_a = np.linalg.eigh(a_op)
            _, eig_b = np.linalg.eigh(b_op)

            ops = []
            for i in range(2):
                for j in range(2):
                    proj_a = np.outer(eig_a[:, i], eig_a[:, i].conjugate())
                    proj_b = np.outer(eig_b[:, j], eig_b[:, j].conjugate())
                    ops.append(kron_chain([proj_a, proj_b]))

            projectors[basis] = ops

    return projectors


def run_measurements(
    rho: np.ndarray,
    operators: Dict[str, List[np.ndarray]],
    shots: int = 2000
) -> Dict[str, Dict]:

    results = {}

    for basis, ops in operators.items():
        probabilities = np.real([np.trace(op @ rho) for op in ops])
        probabilities = np.clip(probabilities, 0, None)

        if np.sum(probabilities) == 0:
            probabilities = np.ones_like(probabilities) / len(probabilities)
        else:
            probabilities = probabilities / np.sum(probabilities)

        counts = np.random.multinomial(shots, probabilities)

        results[basis] = {
            "counts": counts.tolist(),
            "probabilities": probabilities.tolist()
        }

    return results


def fidelity_pure(rho: np.ndarray, state: np.ndarray) -> float:
    return float(np.real(state.conjugate() @ (rho @ state)))


def sqrth(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.maximum(eigenvalues, 0)
    return eigenvectors @ np.diag(np.sqrt(eigenvalues)) @ eigenvectors.conjugate().T


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    sqrt_rho = sqrth(rho)
    product = sqrt_rho @ sigma @ sqrt_rho
    return float(np.real(np.trace(sqrth(product))) ** 2)


def trace_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    diff = rho - sigma
    eigenvalues = np.linalg.eigvals(diff)
    return float(0.5 * np.sum(np.abs(eigenvalues)))
