
import os
import sys
import random
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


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
# CONFIGURATION
# ==========================================

DATASET_DIR = os.path.join(
    BASE_DIR, "data", "worldforge_training"
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "checkpoints"
)

BATCH_SIZE = 2
LEARNING_RATE = 0.001
EPOCHS = 10
VALIDATION_RATIO = 0.20
RANDOM_SEED = 42

DEVICE = torch.device("cpu")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ==========================================
# EPISODE-WISE DATASET SPLIT
# ==========================================

def create_dataset_split(dataset):

    random_generator = random.Random(RANDOM_SEED)

    environment_episodes = defaultdict(set)

    for record in dataset.records:
        environment = record["environment"]
        episode = record["episode"]

        environment_episodes[environment].add(episode)

    train_indices = []
    validation_indices = []

    validation_episodes = {}

    for environment, episodes in sorted(
        environment_episodes.items()
    ):

        episodes = sorted(episodes)

        number_of_validation_episodes = max(
            1,
            round(len(episodes) * VALIDATION_RATIO)
        )

        selected_validation = set(
            random_generator.sample(
                episodes,
                number_of_validation_episodes
            )
        )

        validation_episodes[environment] = sorted(
            selected_validation
        )

    for index, record in enumerate(dataset.records):

        environment = record["environment"]
        episode = record["episode"]

        if episode in validation_episodes[environment]:
            validation_indices.append(index)
        else:
            train_indices.append(index)

    return train_indices, validation_indices


# ==========================================
# TRAINING FUNCTION
# ==========================================

def train():

    print("\n===================================")
    print(" WORLDFORGE MODEL TRAINING")
    print(" WITH EPISODE-WISE VALIDATION")
    print("===================================\n")

    print("Device:", DEVICE)

    torch.manual_seed(RANDOM_SEED)

    dataset = WorldDataset(DATASET_DIR)

    train_indices, validation_indices = (
        create_dataset_split(dataset)
    )

    training_dataset = Subset(
        dataset, train_indices
    )

    validation_dataset = Subset(
        dataset, validation_indices
    )

    train_loader = DataLoader(
        training_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nDataset split completed!")
    print("Training examples:", len(training_dataset))
    print("Validation examples:", len(validation_dataset))

    model = WorldModel().to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_validation_loss = float("inf")

    checkpoint_path = os.path.join(
        CHECKPOINT_DIR,
        "worldforge_model.pth"
    )

    print("\nModel initialized successfully!")

    # ======================================
    # EPOCH LOOP
    # ======================================

    for epoch in range(EPOCHS):

        # ------------------------------
        # TRAINING
        # ------------------------------

        model.train()

        total_train_loss = 0.0

        for batch in train_loader:

            input_images = batch["input"].to(DEVICE)
            actions = batch["action"].to(DEVICE)
            target_images = batch["target"].to(DEVICE)

            optimizer.zero_grad()

            predicted_images = model(
                input_images, actions
            )

            loss = criterion(
                predicted_images, target_images
            )

            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        average_train_loss = (
            total_train_loss / len(train_loader)
        )

        # ------------------------------
        # VALIDATION
        # ------------------------------

        model.eval()

        total_validation_loss = 0.0

        with torch.inference_mode():

            for batch in validation_loader:

                input_images = batch["input"].to(DEVICE)
                actions = batch["action"].to(DEVICE)
                target_images = batch["target"].to(DEVICE)

                predicted_images = model(
                    input_images, actions
                )

                validation_loss = criterion(
                    predicted_images, target_images
                )

                total_validation_loss += (
                    validation_loss.item()
                )

        average_validation_loss = (
            total_validation_loss / len(validation_loader)
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {average_train_loss:.6f} | "
            f"Validation Loss: {average_validation_loss:.6f}"
        )

        # ------------------------------
        # SAVE BEST MODEL
        # ------------------------------

        if average_validation_loss < best_validation_loss:

            best_validation_loss = average_validation_loss

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

            print("Best model checkpoint saved!")

    print("\n===================================")
    print(" TRAINING COMPLETED")
    print("===================================")

    print("Best Validation Loss:", f"{best_validation_loss:.6f}")
    print("Best model saved at:", checkpoint_path)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    train()
