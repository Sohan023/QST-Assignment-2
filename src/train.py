import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pickle
import numpy as np
import time
import os

from model import CholeskyQST
from quantum_utils import fidelity, trace_distance


class QSTDataset(Dataset):
    def __init__(self, file_path):
        with open(file_path, "rb") as f:
            self.samples = pickle.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        features = torch.tensor(sample["features"], dtype=torch.float32)
        target = torch.tensor(sample["target"], dtype=torch.complex64)
        return features, target


def reconstruction_loss(predicted, target):
    return torch.norm(predicted - target) ** 2


def train_model(model, train_loader, val_loader, epochs, device):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for features, target in train_loader:
            features = features.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            prediction = model(features)
            loss = reconstruction_loss(prediction, target)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        epoch_loss /= len(train_loader)

        model.eval()
        total_fidelity = 0.0
        with torch.no_grad():
            for features, target in val_loader:
                features = features.to(device)
                prediction = model(features)

                pred_np = prediction.cpu().numpy()
                target_np = target.numpy()

                for i in range(len(target_np)):
                    total_fidelity += fidelity(pred_np[i], target_np[i])

        avg_fidelity = total_fidelity / len(val_loader.dataset)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Loss: {epoch_loss:.4f} | "
            f"Val Fidelity: {avg_fidelity:.4f}"
        )

    return model


def evaluate_model(model, test_file, device):
    dataset = QSTDataset(test_file)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model.eval()
    fidelities = []
    trace_distances = []
    latencies = []

    with torch.no_grad():
        for features, target in loader:
            features = features.to(device)
            target_np = target.numpy()[0]

            start = time.time()
            prediction = model(features)
            end = time.time()

            latencies.append((end - start) * 1000)

            pred_np = prediction.cpu().numpy()[0]

            fidelities.append(fidelity(pred_np, target_np))
            trace_distances.append(trace_distance(pred_np, target_np))

    mean_fidelity = np.mean(fidelities)
    mean_trace_distance = np.mean(trace_distances)
    mean_latency = np.mean(latencies)

    print("\nEvaluation Results")
    print(f"Mean Fidelity: {mean_fidelity:.4f}")
    print(f"Mean Trace Distance: {mean_trace_distance:.4f}")
    print(f"Inference Latency: {mean_latency:.4f} ms/sample")

    return {
        "mean_fidelity": mean_fidelity,
        "mean_trace_distance": mean_trace_distance,
        "mean_latency_ms": mean_latency
    }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_data = QSTDataset("data/train_data.pkl")
    val_data = QSTDataset("data/val_data.pkl")

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

    model = CholeskyQST().to(device)

    model = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=10,
        device=device
    )

    os.makedirs("outputs", exist_ok=True)
    torch.save(model.state_dict(), "outputs/model.pt")

    evaluate_model(model, "data/bell_test_data.pkl", device=device)
