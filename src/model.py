import torch
import torch.nn as nn

class CholeskyQST(nn.Module):
    def __init__(self, input_dim=36, hidden_dim=64):
        super().__init__()

        # For a 2-qubit system, density matrix dimension d = 4
        # A lower-triangular matrix L has d(d+1)/2 = 10 complex entries
        # Each complex number is represented by real + imaginary parts
        self.matrix_dim = 4
        self.num_params = 20  # 10 real + 10 imaginary

        # Simple MLP suitable for hardware-oriented Track 2
        self.reconstruction_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.num_params)
        )

    def forward(self, measurements):
        """
        Input:
            measurements: Tensor of shape (batch_size, 36)
        Output:
            rho: Reconstructed density matrix of shape (batch_size, 4, 4)
        """

        batch_size = measurements.shape[0]

        # Predict Cholesky parameters
        chol_params = self.reconstruction_net(measurements)

        # Split into real and imaginary parts
        real_part = chol_params[:, :10]
        imag_part = chol_params[:, 10:]

        # Initialize lower-triangular matrix L
        L_real = torch.zeros(
            batch_size, self.matrix_dim, self.matrix_dim,
            device=measurements.device
        )
        L_imag = torch.zeros(
            batch_size, self.matrix_dim, self.matrix_dim,
            device=measurements.device
        )

        # Fill only the lower-triangular entries
        tril_idx = torch.tril_indices(
            row=self.matrix_dim,
            col=self.matrix_dim,
            offset=0
        )

        L_real[:, tril_idx[0], tril_idx[1]] = real_part
        L_imag[:, tril_idx[0], tril_idx[1]] = imag_part

        # Construct complex-valued Cholesky factor
        L = torch.complex(L_real, L_imag)

        # Reconstruct density matrix: rho = L L†
        L_dagger = torch.transpose(L.conj(), 1, 2)
        rho_raw = torch.bmm(L, L_dagger)

        # Normalize to ensure unit trace
        trace = torch.diagonal(
            rho_raw, dim1=-2, dim2=-1
        ).sum(dim=1)

        rho = rho_raw / trace.view(-1, 1, 1)

        return rho
