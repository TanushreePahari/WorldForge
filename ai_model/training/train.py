
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


# ==========================================
# WORLDFORGE PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

sys.path.insert(0, BASE_DIR)

from ai_model.networks.world_model import WorldModel
from ai_model.datasets.world_dataset import WorldDataset


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

DATASET_DIR = os.path.join(
    BASE_DIR,
    "data",
    "worldforge_training"
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR,
    "checkpoints"
)

BATCH_SIZE = 2
LEARNING_RATE = 0.001
EPOCHS = 10

DEVICE = torch.device("cpu")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train():

    print("\n===================================")
    print(" WORLDFORGE MODEL TRAINING")
    print("===================================\n")

    print("Device:", DEVICE)

    # Load dataset.
    dataset = WorldDataset(DATASET_DIR)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Initialize neural network.
    model = WorldModel().to(DEVICE)

    # Loss function.
    criterion = nn.MSELoss()

    # Optimizer.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("Model initialized successfully!")
    print("Training examples:", len(dataset))

    # Training loop.
    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0

        for batch in dataloader:

            input_images = batch["input"].to(DEVICE)
            actions = batch["action"].to(DEVICE)
            target_images = batch["target"].to(DEVICE)

            # Clear previous gradients.
            optimizer.zero_grad()

            # Predict next frame.
            predicted_images = model(
                input_images,
                actions
            )

            # Calculate prediction error.
            loss = criterion(
                predicted_images,
                target_images
            )

            # Backpropagation.
            loss.backward()

            # Update model parameters.
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(dataloader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {average_loss:.6f}"
        )

    # Save model checkpoint.
    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "worldforge_model.pth"
    )

    torch.save(
        model.state_dict(),
        checkpoint_path
    )

    print("\n===================================")
    print(" TRAINING COMPLETED")
    print("===================================")

    print("Model saved at:", checkpoint_path)


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    train()
