
import os
import sys
import csv
from collections import defaultdict

import torch

# ==========================================
# WORLDFORGE PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

sys.path.insert(0, BASE_DIR)

from ai_model.datasets.world_dataset import WorldDataset
from ai_model.networks.world_model import WorldModel
from ai_model.training.train import create_dataset_split


# ==========================================
# CONFIGURATION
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

BASELINE_PATH = os.path.join(
    CHECKPOINT_DIR,
    "worldforge_model.pth"
)

SCHEDULED_PATH = os.path.join(
    CHECKPOINT_DIR,
    "worldforge_model_scheduled_sampling.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "scheduled_sampling_validation"
)

CSV_PATH = os.path.join(
    OUTPUT_DIR,
    "validation_results.csv"
)

DEVICE = torch.device("cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# LOAD MODEL
# ==========================================

def load_model(checkpoint_path):

    if not os.path.exists(checkpoint_path):

        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    model = WorldModel().to(DEVICE)

    state = torch.load(
        checkpoint_path,
        map_location=DEVICE
    )

    model.load_state_dict(state)

    model.eval()

    return model


# ==========================================
# GROUP VALIDATION EPISODES
# ==========================================

def group_validation_episodes(dataset):

    _, validation_indices = create_dataset_split(
        dataset
    )

    episodes = defaultdict(list)

    for index in validation_indices:

        record = dataset.records[index]

        key = (
            record["environment"],
            record["episode"]
        )

        episodes[key].append(index)

    # Sort each episode by chronological step.
    for key in episodes:

        episodes[key].sort(
            key=lambda index: int(
                dataset.records[index]["step"]
            )
        )

    return episodes


# ==========================================
# EVALUATE BOTH MODELS
# ==========================================

def evaluate_models(
    dataset,
    episodes,
    baseline_model,
    scheduled_model
):

    results = []

    print("\nStarting autoregressive validation...")

    sorted_episodes = sorted(
        episodes.items()
    )

    for episode_number, (
        episode_key,
        indices
    ) in enumerate(
        sorted_episodes,
        start=1
    ):

        environment, episode = episode_key

        print(
            f"\nEpisode {episode_number}/{len(episodes)}"
            f" | Environment: {environment}"
            f" | Episode: {episode}"
        )

        if not indices:
            continue

        # ----------------------------------
        # INITIAL INPUT
        # ----------------------------------

        # Both models receive the same real
        # initial frame from the validation episode.

        first_sample = dataset[indices[0]]

        baseline_input = (
            first_sample["input"]
            .unsqueeze(0)
            .to(DEVICE)
        )

        scheduled_input = baseline_input.clone()

        # ----------------------------------
        # AUTOREGRESSIVE PREDICTION LOOP
        # ----------------------------------

        for index in indices:

            sample = dataset[index]

            action = (
                sample["action"]
                .unsqueeze(0)
                .to(DEVICE)
            )

            target = (
                sample["target"]
                .unsqueeze(0)
                .to(DEVICE)
            )

            # Predict using both models.
            with torch.no_grad():

                baseline_prediction = baseline_model(
                    baseline_input,
                    action
                )

                scheduled_prediction = scheduled_model(
                    scheduled_input,
                    action
                )

            # ----------------------------------
            # CALCULATE MAE
            # ----------------------------------

            baseline_mae = torch.mean(
                torch.abs(
                    baseline_prediction - target
                )
            ).item()

            scheduled_mae = torch.mean(
                torch.abs(
                    scheduled_prediction - target
                )
            ).item()

            record = dataset.records[index]

            results.append({

                "environment": environment,

                "episode": episode,

                "step": record["step"],

                "action": record["action"],

                "baseline_mae": baseline_mae,

                "scheduled_mae": scheduled_mae

            })

            print(
                f"Step {record['step']} "
                f"| Action {record['action']} "
                f"| Baseline {baseline_mae:.6f} "
                f"| Scheduled {scheduled_mae:.6f}"
            )

            # ----------------------------------
            # AUTOREGRESSIVE FEEDBACK
            # ----------------------------------

            # Each model receives its own
            # previous prediction as next input.

            baseline_input = (
                baseline_prediction.detach()
            )

            scheduled_input = (
                scheduled_prediction.detach()
            )

    return results


# ==========================================
# SAVE RESULTS TO CSV
# ==========================================

def save_results(results):

    if not results:

        raise ValueError(
            "No validation results were generated."
        )

    fieldnames = [
        "environment",
        "episode",
        "step",
        "action",
        "baseline_mae",
        "scheduled_mae"
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(results)

    print(
        f"\nResults saved successfully:"
        f"\n{CSV_PATH}"
    )


# ==========================================
# PRINT VALIDATION SUMMARY
# ==========================================

def print_summary(results):

    if not results:

        raise ValueError(
            "Cannot calculate summary without results."
        )

    # ----------------------------------
    # OVERALL MAE
    # ----------------------------------

    baseline_values = [
        row["baseline_mae"]
        for row in results
    ]

    scheduled_values = [
        row["scheduled_mae"]
        for row in results
    ]

    baseline_average = sum(
        baseline_values
    ) / len(baseline_values)

    scheduled_average = sum(
        scheduled_values
    ) / len(scheduled_values)

    improvement = (

        (baseline_average - scheduled_average)
        / baseline_average * 100

        if baseline_average > 0

        else 0
    )

    # ----------------------------------
    # COUNT SCHEDULED SAMPLING WINS
    # ----------------------------------

    scheduled_wins = sum(

        row["scheduled_mae"] < row["baseline_mae"]

        for row in results
    )

    # ----------------------------------
    # COUNT UNIQUE EPISODES
    # ----------------------------------

    unique_episodes = {

        (
            row["environment"],
            row["episode"]
        )

        for row in results
    }

    # ----------------------------------
    # GROUP RESULTS BY ENVIRONMENT
    # ----------------------------------

    environment_results = defaultdict(list)

    for row in results:

        environment_results[
            row["environment"]
        ].append(row)

    # ----------------------------------
    # PRINT SUMMARY
    # ----------------------------------

    print("\n===================================")
    print(" WORLDFORGE VALIDATION SUMMARY")
    print("===================================")

    print(
        f"Validation environments: "
        f"{len(environment_results)}"
    )

    print(
        f"Validation episodes: "
        f"{len(unique_episodes)}"
    )

    print(
        f"Prediction steps: "
        f"{len(results)}"
    )

    print("\n--- OVERALL RESULTS ---")

    print(
        f"Baseline average MAE: "
        f"{baseline_average:.6f}"
    )

    print(
        f"Scheduled average MAE: "
        f"{scheduled_average:.6f}"
    )

    print(
        f"MAE improvement: "
        f"{improvement:.2f}%"
    )

    print(
        f"Scheduled Sampling wins: "
        f"{scheduled_wins}/{len(results)} steps"
    )

    # ----------------------------------
    # ENVIRONMENT-WISE RESULTS
    # ----------------------------------

    print("\n--- ENVIRONMENT RESULTS ---")

    for environment in sorted(environment_results):

        rows = environment_results[environment]

        baseline_avg = sum(
            row["baseline_mae"]
            for row in rows
        ) / len(rows)

        scheduled_avg = sum(
            row["scheduled_mae"]
            for row in rows
        ) / len(rows)

        print(f"\n{environment}")

        print(
            f"  Prediction steps: {len(rows)}"
        )

        print(
            f"  Baseline MAE: {baseline_avg:.6f}"
        )

        print(
            f"  Scheduled MAE: {scheduled_avg:.6f}"
        )

    print("\n===================================")
    print(" VALIDATION COMPLETE")
    print("===================================")


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    print("\n===================================")
    print(" WORLDFORGE UNSEEN SEQUENCE TEST")
    print("===================================")

    # Load dataset.
    dataset = WorldDataset(
        DATASET_DIR
    )

    # Select held-out episodes.
    episodes = group_validation_episodes(
        dataset
    )

    total_steps = sum(
        len(indices)
        for indices in episodes.values()
    )

    print(
        f"\nValidation episodes: "
        f"{len(episodes)}"
    )

    print(
        f"Validation prediction steps: "
        f"{total_steps}"
    )

    if not episodes:

        raise ValueError(
            "No validation episodes found."
        )

    # Load baseline checkpoint.
    print("\nLoading baseline model...")

    baseline_model = load_model(
        BASELINE_PATH
    )

    print(
        "Baseline model loaded successfully."
    )

    # Load Scheduled Sampling checkpoint.
    print("\nLoading Scheduled Sampling model...")

    scheduled_model = load_model(
        SCHEDULED_PATH
    )

    print(
        "Scheduled Sampling model loaded successfully."
    )

    # Run evaluation.
    results = evaluate_models(
        dataset,
        episodes,
        baseline_model,
        scheduled_model
    )

    # Save CSV.
    save_results(results)

    # Print final summary.
    print_summary(results)


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
