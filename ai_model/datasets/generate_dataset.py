
import os
import sys
import json
import glob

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


# ==========================================
# DATASET CONFIGURATION
# ==========================================

SOURCE_DIR = os.path.join(
    BASE_DIR,
    "data",
    "environments"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "worldforge_training"
)

IMAGE_SIZE = 128

ACTIONS = ["W", "A", "S", "D", "E"]

SUPPORTED_FORMATS = (".png", ".jpg", ".jpeg")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# CLEAN OLD GENERATED DATA
# ==========================================

def clean_old_dataset():

    patterns = [
        "input_*.png",
        "target_*.png"
    ]

    for pattern in patterns:

        files = glob.glob(
            os.path.join(OUTPUT_DIR, pattern)
        )

        for file_path in files:
            os.remove(file_path)

    metadata_path = os.path.join(
        OUTPUT_DIR,
        "metadata.json"
    )

    if os.path.exists(metadata_path):
        os.remove(metadata_path)


# ==========================================
# DATASET GENERATION
# ==========================================

def generate_dataset():

    print("\n===================================")
    print(" WORLDFORGE SEQUENTIAL DATASET")
    print("===================================\n")

    if not os.path.isdir(SOURCE_DIR):
        raise FileNotFoundError(
            f"Environment folder not found: {SOURCE_DIR}"
        )

    environment_files = sorted(
        file_name
        for file_name in os.listdir(SOURCE_DIR)
        if file_name.lower().endswith(SUPPORTED_FORMATS)
    )

    if not environment_files:
        raise ValueError(
            "No environment images found."
        )

    print("Environments found:", len(environment_files))

    # Remove previous generated examples.
    clean_old_dataset()

    records = []
    example_index = 0

    for environment_name in environment_files:

        image_path = os.path.join(
            SOURCE_DIR,
            environment_name
        )

        print(f"\nProcessing: {environment_name}")

        # Resize source environment before simulation.
        with Image.open(image_path) as source_image:

            prepared_image = source_image.convert(
                "RGB"
            ).resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            temp_image_path = os.path.join(
                OUTPUT_DIR,
                "_temporary_environment.png"
            )

            prepared_image.save(temp_image_path)

        # Initialize one engine per environment.
        engine = WorldEngine(temp_image_path)

        # Reset only once before the action sequence.
        engine.reset()

        # Execute actions sequentially.
        for step, action in enumerate(ACTIONS, start=1):

            # Previous state.
            input_image = engine.current_image.copy()

            # Generate next state.
            target_image = engine.process_action(action)

            input_filename = (
                f"input_{example_index}.png"
            )

            target_filename = (
                f"target_{example_index}.png"
            )

            input_path = os.path.join(
                OUTPUT_DIR,
                input_filename
            )

            target_path = os.path.join(
                OUTPUT_DIR,
                target_filename
            )

            input_image.save(input_path)
            target_image.save(target_path)

            records.append({
                "environment": environment_name,
                "step": step,
                "input": input_filename,
                "action": action,
                "target": target_filename
            })

            print(
                f"  Step {step}: {action} generated"
            )

            example_index += 1

        # Remove temporary resized image.
        if os.path.exists(temp_image_path):
            os.remove(temp_image_path)

    # ======================================
    # SAVE METADATA
    # ======================================

    metadata_path = os.path.join(
        OUTPUT_DIR,
        "metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(records, file, indent=4)

    # ======================================
    # COMPLETION REPORT
    # ======================================

    print("\n===================================")
    print(" DATASET GENERATION COMPLETED")
    print("===================================")

    print("Environments:", len(environment_files))
    print("Actions per environment:", len(ACTIONS))
    print("Total examples:", len(records))
    print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)
    print("Dataset location:", OUTPUT_DIR)


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":
    generate_dataset()
