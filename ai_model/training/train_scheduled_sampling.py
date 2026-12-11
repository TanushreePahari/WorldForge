
import os
import sys
import random
from collections import defaultdict

import torch
import torch.nn as nn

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
from ai_model.training.train import create_dataset_split


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_DIR = os.path.join(
    BASE_DIR, "data", "worldforge_training"
)

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "checkpoints"
)

BASELINE_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR, "worldforge_model.pth"
)

EXPERIMENTAL_CHECKPOINT = os.path.join(
    CHECKPOINT_DIR,
    "worldforge_model_scheduled_sampling.pth"
)

EPOCHS = 10
LEARNING_RATE = 0.0001
RANDOM_SEED = 42

# Probability of using the model's own prediction.
START_PREDICTION_PROBABILITY = 0.10
END_PREDICTION_PROBABILITY = 0.50

DEVICE = torch.device("cpu")

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


# ==========================================
# GROUP EPISODES
# ==========================================

def group_episodes(dataset, selected_indices):

    episodes = defaultdict(list)

    for index in selected_indices:

        record = dataset.records[index]

        key = (
            record["environment"],
            record["episode"]
        )

        episodes[key].append(index)

    # Keep transitions in chronological order.
    grouped_episodes = []

    for key in sorted(episodes):

        indices = sorted(
            episodes[key],
            key=lambda index: dataset.records[index]["step"]
        )

        grouped_episodes.append(indices)

    return grouped_episodes


# ==========================================
# SCHEDULED SAMPLING PROBABILITY
# ==========================================

def get_prediction_probability(epoch):

    if EPOCHS <= 1:
        return END_PREDICTION_PROBABILITY

    progress = epoch / (EPOCHS - 1)

    probability = (
        START_PREDICTION_PROBABILITY
        + progress * (
            END_PREDICTION_PROBABILITY
            - START_PREDICTION_PROBABILITY
        )
    )

    return probability


# ==========================================
# TRAIN ONE EPISODE
# ==========================================

def train_episode(
    model,
    dataset,
    episode_indices,
    optimizer,
    criterion,
    prediction_probability
):

    optimizer.zero_grad()

    # Start with the real initial frame.
    first_sample = dataset[episode_indices[0]]

    current_input = first_sample["input"].unsqueeze(0).to(DEVICE)

    total_loss = 0.0

    for step, index in enumerate(episode_indices):

        sample = dataset[index]

        action = sample["action"].unsqueeze(0).to(DEVICE)

        target = sample["target"].unsqueeze(0).to(DEVICE)

        # Predict the next frame.
        prediction = model(
            current_input,
            action
        )

        loss = criterion(
            prediction,
            target
        )

        total_loss = total_loss + loss

        # Decide which frame will be used next.
        if step < len(episode_indices) - 1:

            use_prediction = (
                random.random() < prediction_probability
            )

            if use_prediction:

                # Feed the model's own prediction.
                current_input = prediction.detach()

            else:

                # Use the actual next input frame.
                next_index = episode_indices[step + 1]

                next_sample = dataset[next_index]

                current_input = (
                    next_sample["input"]
                    .unsqueeze(0)
                    .to(DEVICE)
                )

    average_loss = total_loss / len(episode_indices)

    average_loss.backward()

    # Prevent unusually large gradients.
    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=1.0
    )

    optimizer.step()

    return average_loss.item()


# ==========================================
# AUTOREGRESSIVE VALIDATION
# ==========================================

def validate_episode(
    model,
    dataset,
    episode_indices,
    criterion
):

    first_sample = dataset[episode_indices[0]]

    current_input = (
        first_sample["input"]
        .unsqueeze(0)
        .to(DEVICE)
    )

    total_loss = 0.0

    for index in episode_indices:

        sample = dataset[index]

        action = sample["action"].unsqueeze(0).to(DEVICE)

        target = sample["target"].unsqueeze(0).to(DEVICE)

        prediction = model(
            current_input,
            action
        )

        loss = criterion(
            prediction,
            target
        )

        total_loss += loss.item()

        # Always feed the prediction into the next step.
        current_input = prediction.detach()

    return total_loss / len(episode_indices)


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def train():

    print("\n===================================")
    print(" WORLDFORGE SCHEDULED SAMPLING")
    print(" EXPERIMENTAL TRAINING")
    print("===================================\n")

    print("Device:", DEVICE)

    random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    # ------------------------------
    # LOAD DATASET
    # ------------------------------

    dataset = WorldDataset(DATASET_DIR)

    train_indices, validation_indices = (
        create_dataset_split(dataset)
    )

    training_episodes = group_episodes(
        dataset,
        train_indices
    )

    validation_episodes = group_episodes(
        dataset,
        validation_indices
    )

    print("\nDataset split completed!")

    print("Training episodes:", len(training_episodes))
    print("Validation episodes:", len(validation_episodes))

    # ------------------------------
    # LOAD BASELINE MODEL
    # ------------------------------

    if not os.path.exists(BASELINE_CHECKPOINT):

        raise FileNotFoundError(
            "Baseline checkpoint not found: "
            + BASELINE_CHECKPOINT
        )

    model = WorldModel().to(DEVICE)

    baseline_state = torch.load(
        BASELINE_CHECKPOINT,
        map_location=DEVICE
    )

    model.load_state_dict(baseline_state)

    print("\nBaseline model loaded successfully!")

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Preserve the original baseline as the initial
    # experimental checkpoint.
    torch.save(
        model.state_dict(),
        EXPERIMENTAL_CHECKPOINT
    )

    best_validation_loss = float("inf")

    # ======================================
    # EPOCH LOOP
    # ======================================

    for epoch in range(EPOCHS):

        prediction_probability = (
            get_prediction_probability(epoch)
        )

        model.train()

        total_training_loss = 0.0

        shuffled_episodes = training_episodes.copy()

        random.shuffle(shuffled_episodes)

        # ------------------------------
        # TRAINING
        # ------------------------------

        for episode_indices in shuffled_episodes:

            episode_loss = train_episode(
                model,
                dataset,
                episode_indices,
                optimizer,
                criterion,
                prediction_probability
            )

            total_training_loss += episode_loss

        average_training_loss = (
            total_training_loss / len(training_episodes)
        )

        # ------------------------------
        # AUTOREGRESSIVE VALIDATION
        # ------------------------------

        model.eval()

        total_validation_loss = 0.0

        with torch.inference_mode():

            for episode_indices in validation_episodes:

                episode_loss = validate_episode(
                    model,
                    dataset,
                    episode_indices,
                    criterion
                )

                total_validation_loss += episode_loss

        average_validation_loss = (
            total_validation_loss / len(validation_episodes)
        )

        print(
            f"\nEpoch [{epoch + 1}/{EPOCHS}]"
        )

        print(
            f"Prediction Probability: "
            f"{prediction_probability:.2f}"
        )

        print(
            f"Training Loss: {average_training_loss:.6f}"
        )

        print(
            f"Autoregressive Validation Loss: "
            f"{average_validation_loss:.6f}"
        )

        # ------------------------------
        # SAVE BEST EXPERIMENTAL MODEL
        # ------------------------------

        if average_validation_loss < best_validation_loss:

            best_validation_loss = average_validation_loss

            torch.save(
                model.state_dict(),
                EXPERIMENTAL_CHECKPOINT
            )

            print("Best experimental checkpoint saved!")

    print("\n===================================")
    print(" SCHEDULED SAMPLING COMPLETED")
    print("===================================")

    print(
        "Best autoregressive validation loss:",
        f"{best_validation_loss:.6f}"
    )

    print(
        "Experimental checkpoint:",
        EXPERIMENTAL_CHECKPOINT
    )

    print(
        "\nOriginal baseline checkpoint remains unchanged."
    )


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    train()
