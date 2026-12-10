
import os
import sys
import json
import glob
import random

from PIL import Image


# ==========================================
# WORLDFORGE PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

BACKEND_DIR = os.path.join(BASE_DIR, "backend")
sys.path.insert(0, BACKEND_DIR)

from simulator.engine.world_engine import WorldEngine


SOURCE_DIR = os.path.join(
    BASE_DIR, "data", "environments"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "data", "worldforge_training"
)


# ==========================================
# DATASET CONFIGURATION
# ==========================================

IMAGE_SIZE = 128

EPISODES_PER_ENVIRONMENT = 20
ACTIONS_PER_EPISODE = 10

MOVEMENT_ACTIONS = ["W", "A", "S", "D"]

RANDOM_SEED = 42

SUPPORTED_FORMATS = (".png", ".jpg", ".jpeg")


# ==========================================
# CLEAN OLD DATASET
# ==========================================

def clean_old_dataset():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for pattern in ("input_*.png", "target_*.png"):

        for file_path in glob.glob(
            os.path.join(OUTPUT_DIR, pattern)
        ):
            os.remove(file_path)

    metadata_path = os.path.join(
        OUTPUT_DIR, "metadata.json"
    )

    if os.path.exists(metadata_path):
        os.remove(metadata_path)


# ==========================================
# GENERATE VARIED ACTION SEQUENCE
# ==========================================

def generate_action_sequence(rng):

    actions = [
        rng.choice(MOVEMENT_ACTIONS)
        for _ in range(ACTIONS_PER_EPISODE)
    ]

    # Include one interaction action in each episode.
    interaction_position = rng.randrange(
        ACTIONS_PER_EPISODE
    )

    actions[interaction_position] = "E"

    return actions


# ==========================================
# GENERATE DATASET
# ==========================================

def generate_dataset():

    print("\n===================================")
    print(" WORLDFORGE DATASET GENERATION")
    print("===================================\n")

    if not os.path.exists(SOURCE_DIR):
        raise FileNotFoundError(
            f"Environment directory not found: {SOURCE_DIR}"
        )

    environment_files = sorted([
        file_name
        for file_name in os.listdir(SOURCE_DIR)
        if file_name.lower().endswith(SUPPORTED_FORMATS)
    ])

    if not environment_files:
        raise ValueError("No environment images found.")

    rng = random.Random(RANDOM_SEED)

    clean_old_dataset()

    metadata = []
    sample_number = 0

    print("Environments:", len(environment_files))
    print("Episodes per environment:", EPISODES_PER_ENVIRONMENT)
    print("Actions per episode:", ACTIONS_PER_EPISODE)

    for environment_name in environment_files:

        environment_path = os.path.join(
            SOURCE_DIR,
            environment_name
        )

        temporary_path = os.path.join(
            OUTPUT_DIR,
            "_temporary_environment.png"
        )

        print(f"\nProcessing: {environment_name}")

        # Resize environment.
        with Image.open(environment_path) as image:

            image = image.convert("RGB")

            image = image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            image.save(temporary_path)

        try:

            for episode in range(
                EPISODES_PER_ENVIRONMENT
            ):

                engine = WorldEngine(temporary_path)

                engine.reset()

                action_sequence = generate_action_sequence(
                    rng
                )

                for step, action in enumerate(
                    action_sequence,
                    start=1
                ):

                    input_filename = (
                        f"input_{sample_number:05d}.png"
                    )

                    target_filename = (
                        f"target_{sample_number:05d}.png"
                    )

                    input_path = os.path.join(
                        OUTPUT_DIR,
                        input_filename
                    )

                    target_path = os.path.join(
                        OUTPUT_DIR,
                        target_filename
                    )

                    # Save current frame.
                    engine.current_image.save(input_path)

                    # Apply action and generate next frame.
                    target_image = engine.process_action(action)

                    target_image.save(target_path)

                    metadata.append({
                        "environment": environment_name,
                        "episode": episode + 1,
                        "step": step,
                        "input": input_filename,
                        "action": action,
                        "target": target_filename
                    })

                    sample_number += 1

                print(
                    f"  Episode {episode + 1}/"
                    f"{EPISODES_PER_ENVIRONMENT} completed"
                )

        finally:

            if os.path.exists(temporary_path):
                os.remove(temporary_path)

    # Save metadata.
    metadata_path = os.path.join(
        OUTPUT_DIR,
        "metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n===================================")
    print(" DATASET GENERATION COMPLETED")
    print("===================================")

    print("Total environments:", len(environment_files))

    print(
        "Total episodes:",
        len(environment_files) * EPISODES_PER_ENVIRONMENT
    )

    print("Total training examples:", len(metadata))

    print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)

    print("Output directory:", OUTPUT_DIR)


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    generate_dataset()
