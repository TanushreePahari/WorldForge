
import os
import sys
import csv
import random

import torch
from PIL import Image
from torchvision import transforms


# ==========================================
# WORLDFORGE PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

BACKEND_DIR = os.path.join(BASE_DIR, "backend")

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, BACKEND_DIR)

from ai_model.networks.world_model import WorldModel
from simulator.engine.world_engine import WorldEngine


# ==========================================
# CONFIGURATION
# ==========================================

ENVIRONMENT_DIR = os.path.join(
    BASE_DIR, "data", "environments"
)

BASELINE_PATH = os.path.join(
    BASE_DIR, "checkpoints",
    "worldforge_model.pth"
)

SCHEDULED_PATH = os.path.join(
    BASE_DIR, "checkpoints",
    "worldforge_model_scheduled_sampling.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs",
    "long_horizon_prediction"
)

CSV_PATH = os.path.join(
    OUTPUT_DIR, "long_horizon_results.csv"
)

IMAGE_SIZE = 128
SEQUENCE_LENGTH = 30
NUMBER_OF_ROLLOUTS = 3

MOVEMENT_ACTIONS = ["W", "A", "S", "D"]

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4
}

SUPPORTED_FORMATS = (".png", ".jpg", ".jpeg")

DEVICE = torch.device("cpu")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ==========================================
# GET ENVIRONMENT FILES
# ==========================================

def get_environment_files():

    if not os.path.exists(ENVIRONMENT_DIR):
        raise FileNotFoundError(
            f"Environment directory not found: {ENVIRONMENT_DIR}"
        )

    environment_files = sorted([
        filename
        for filename in os.listdir(ENVIRONMENT_DIR)
        if filename.lower().endswith(SUPPORTED_FORMATS)
    ])

    if not environment_files:
        raise ValueError("No environment images found.")

    return environment_files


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
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ==========================================
# GENERATE ACTION SEQUENCE
# ==========================================

def generate_action_sequence(seed):

    if SEQUENCE_LENGTH <= 0 or SEQUENCE_LENGTH % 10 != 0:
        raise ValueError(
            "SEQUENCE_LENGTH must be a positive multiple of 10."
        )

    rng = random.Random(seed)

    actions = []

    number_of_blocks = SEQUENCE_LENGTH // 10

    for _ in range(number_of_blocks):

        block = [
            rng.choice(MOVEMENT_ACTIONS)
            for _ in range(10)
        ]

        interaction_position = rng.randrange(10)

        block[interaction_position] = "E"

        actions.extend(block)

    if len(actions) != SEQUENCE_LENGTH:
        raise ValueError(
            "Generated action sequence has an incorrect length."
        )

    return actions


# ==========================================
# IMAGE TO TENSOR
# ==========================================

def image_to_tensor(image):

    image = image.convert("RGB")

    tensor = IMAGE_TRANSFORM(image)

    return tensor.unsqueeze(0).to(DEVICE)


# ==========================================
# CALCULATE MAE
# ==========================================

def calculate_mae(prediction, target):

    return torch.mean(
        torch.abs(prediction - target)
    ).item()


# ==========================================
# EVALUATE ONE ROLLOUT
# ==========================================

def evaluate_rollout(
    environment_name,
    environment_path,
    rollout_number,
    baseline_model,
    scheduled_model,
    seed
):

    print(
        f"\nEnvironment: {environment_name}"
        f" | Rollout: {rollout_number}"
    )

    with Image.open(environment_path) as image:

        resized_image = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

    temporary_path = os.path.join(
        OUTPUT_DIR,
        "_temporary_environment.png"
    )

    resized_image.save(temporary_path)

    try:

        engine = WorldEngine(temporary_path)

        initial_frame = engine.reset()

        baseline_input = image_to_tensor(initial_frame)

        scheduled_input = baseline_input.clone()

        actions = generate_action_sequence(seed)

        results = []

        for step, action in enumerate(actions, start=1):

            action_tensor = torch.tensor(
                [ACTION_TO_INDEX[action]],
                dtype=torch.long,
                device=DEVICE
            )

            # Generate actual next frame.
            actual_frame = engine.process_action(action)

            target = image_to_tensor(actual_frame)

            # Generate predictions.
            with torch.inference_mode():

                baseline_prediction = baseline_model(
                    baseline_input,
                    action_tensor
                )

                scheduled_prediction = scheduled_model(
                    scheduled_input,
                    action_tensor
                )

            # Calculate prediction errors.
            baseline_mae = calculate_mae(
                baseline_prediction,
                target
            )

            scheduled_mae = calculate_mae(
                scheduled_prediction,
                target
            )

            results.append({
                "environment": environment_name,
                "rollout": rollout_number,
                "step": step,
                "action": action,
                "baseline_mae": baseline_mae,
                "scheduled_mae": scheduled_mae
            })

            # Autoregressive feedback.
            baseline_input = baseline_prediction.detach()

            scheduled_input = scheduled_prediction.detach()

            if step % 10 == 0:

                print(
                    f"  Step {step}/{SEQUENCE_LENGTH}"
                    f" | Baseline: {baseline_mae:.6f}"
                    f" | Scheduled: {scheduled_mae:.6f}"
                )

        return results

    finally:

        if os.path.exists(temporary_path):
            os.remove(temporary_path)


# ==========================================
# EVALUATE ALL ENVIRONMENTS
# ==========================================

def evaluate_all_environments(
    baseline_model,
    scheduled_model,
    environment_files
):

    all_results = []

    print("\n===================================")
    print(" WORLDFORGE LONG-HORIZON TEST")
    print("===================================")

    print("Environments:", len(environment_files))
    print("Rollouts per environment:", NUMBER_OF_ROLLOUTS)
    print("Actions per rollout:", SEQUENCE_LENGTH)

    print(
        "Total prediction steps:",
        len(environment_files)
        * NUMBER_OF_ROLLOUTS
        * SEQUENCE_LENGTH
    )

    for environment_index, environment_name in enumerate(
        environment_files
    ):

        environment_path = os.path.join(
            ENVIRONMENT_DIR,
            environment_name
        )

        for rollout_number in range(
            1, NUMBER_OF_ROLLOUTS + 1
        ):

            seed = (
                2026
                + environment_index * 100
                + rollout_number
            )

            results = evaluate_rollout(
                environment_name,
                environment_path,
                rollout_number,
                baseline_model,
                scheduled_model,
                seed
            )

            all_results.extend(results)

    return all_results


# ==========================================
# SAVE CSV RESULTS
# ==========================================

def save_results(results):

    if not results:
        raise ValueError(
            "Cannot save CSV because no results were generated."
        )

    fieldnames = [
        "environment",
        "rollout",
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

    print("\nResults saved:", CSV_PATH)


# ==========================================
# PRINT SUMMARY
# ==========================================

def print_summary(results):

    if not results:
        raise ValueError(
            "No prediction results available."
        )

    print("\n===================================")
    print(" LONG-HORIZON VALIDATION SUMMARY")
    print("===================================")

    print("Total prediction steps:", len(results))

    horizon_ranges = [
        ("Steps 1-10", 1, 10),
        ("Steps 11-20", 11, 20),
        ("Steps 21-30", 21, 30)
    ]

    for label, start, end in horizon_ranges:

        rows = [
            row for row in results
            if start <= row["step"] <= end
        ]

        if not rows:
            raise ValueError(
                f"No results available for {label}."
            )

        baseline_average = sum(
            row["baseline_mae"] for row in rows
        ) / len(rows)

        scheduled_average = sum(
            row["scheduled_mae"] for row in rows
        ) / len(rows)

        improvement = (
            (baseline_average - scheduled_average)
            / baseline_average * 100
            if baseline_average > 0 else 0
        )

        print(f"\n{label}")

        print(f"  Baseline MAE: {baseline_average:.6f}")

        print(f"  Scheduled MAE: {scheduled_average:.6f}")

        print(f"  Improvement: {improvement:.2f}%")

    baseline_average = sum(
        row["baseline_mae"] for row in results
    ) / len(results)

    scheduled_average = sum(
        row["scheduled_mae"] for row in results
    ) / len(results)

    wins = sum(
        row["scheduled_mae"] < row["baseline_mae"]
        for row in results
    )

    print("\nOVERALL")

    print(f"Baseline MAE: {baseline_average:.6f}")

    print(f"Scheduled MAE: {scheduled_average:.6f}")

    print(f"Scheduled wins: {wins}/{len(results)}")

    print("\n===================================")
    print(" TEST COMPLETE")
    print("===================================")


# ==========================================
# MAIN
# ==========================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading baseline model...")

    baseline_model = load_model(BASELINE_PATH)

    print("Baseline model loaded.")

    print("\nLoading Scheduled Sampling model...")

    scheduled_model = load_model(SCHEDULED_PATH)

    print("Scheduled Sampling model loaded.")

    environment_files = get_environment_files()

    results = evaluate_all_environments(
        baseline_model,
        scheduled_model,
        environment_files
    )

    expected_steps = (
        len(environment_files)
        * NUMBER_OF_ROLLOUTS
        * SEQUENCE_LENGTH
    )

    if len(results) != expected_steps:

        raise ValueError(
            f"Expected {expected_steps} results, "
            f"received {len(results)}."
        )

    save_results(results)

    print_summary(results)


if __name__ == "__main__":

    main()
