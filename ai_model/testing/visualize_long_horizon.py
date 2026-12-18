
import os
import sys

import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

BACKEND_DIR = os.path.join(BASE_DIR, "backend")

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# IMPORT LONG-HORIZON TESTING COMPONENTS
# ==========================================

from test_long_horizon_prediction import (
    WorldEngine,
    ENVIRONMENT_DIR,
    BASELINE_PATH,
    SCHEDULED_PATH,
    OUTPUT_DIR,
    IMAGE_SIZE,
    ACTION_TO_INDEX,
    DEVICE,
    get_environment_files,
    load_model,
    generate_action_sequence,
    image_to_tensor,
)


# ==========================================
# VISUALIZATION CONFIGURATION
# ==========================================

SELECTED_ENVIRONMENT = "warehouse.png"

ROLLOUT_NUMBER = 1

CHECKPOINT_STEPS = [1, 10, 20, 30]

VISUAL_OUTPUT_DIR = os.path.join(
    OUTPUT_DIR,
    "visual_comparison"
)

TRANSFORM_TO_IMAGE = transforms.ToPILImage()


# ==========================================
# CREATE COMPARISON IMAGE
# ==========================================

def create_comparison_image(saved_frames):

    columns = [
        "Actual Engine",
        "Baseline",
        "Scheduled Sampling"
    ]

    cell_width = 160
    cell_height = IMAGE_SIZE + 25
    header_height = 35

    canvas = Image.new(
        "RGB",
        (
            cell_width * 3,
            header_height + cell_height * len(CHECKPOINT_STEPS)
        ),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for column_index, heading in enumerate(columns):

        x = column_index * cell_width + 5

        draw.text(
            (x, 10),
            heading,
            fill="black"
        )

    for row_index, step in enumerate(CHECKPOINT_STEPS):

        frames = saved_frames[step]

        y = header_height + row_index * cell_height

        draw.text(
            (5, y + 2),
            f"Step {step}",
            fill="black"
        )

        frame_y = y + 25

        for column_index, frame in enumerate(frames):

            x = column_index * cell_width + 16

            canvas.paste(
                frame,
                (x, frame_y)
            )

    return canvas


# ==========================================
# VISUALIZE ONE AUTOREGRESSIVE ROLLOUT
# ==========================================

def visualize_rollout(
    environment_name,
    environment_index,
    baseline_model,
    scheduled_model
):

    environment_path = os.path.join(
        ENVIRONMENT_DIR,
        environment_name
    )

    print("\nEnvironment:", environment_name)
    print("Rollout:", ROLLOUT_NUMBER)

    with Image.open(environment_path) as image:

        resized_image = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

    temporary_path = os.path.join(
        VISUAL_OUTPUT_DIR,
        "_temporary_environment.png"
    )

    resized_image.save(temporary_path)

    try:

        engine = WorldEngine(temporary_path)

        initial_frame = engine.reset()

        baseline_input = image_to_tensor(initial_frame)

        scheduled_input = baseline_input.clone()

        seed = (
            2026
            + environment_index * 100
            + ROLLOUT_NUMBER
        )

        actions = generate_action_sequence(seed)

        saved_frames = {}

        for step, action in enumerate(actions, start=1):

            action_tensor = torch.tensor(
                [ACTION_TO_INDEX[action]],
                dtype=torch.long,
                device=DEVICE
            )

            actual_frame = engine.process_action(action)

            with torch.inference_mode():

                baseline_prediction = baseline_model(
                    baseline_input,
                    action_tensor
                )

                scheduled_prediction = scheduled_model(
                    scheduled_input,
                    action_tensor
                )

            if step in CHECKPOINT_STEPS:

                actual_image = actual_frame.convert(
                    "RGB"
                ).resize(
                    (IMAGE_SIZE, IMAGE_SIZE)
                )

                baseline_image = TRANSFORM_TO_IMAGE(
                    baseline_prediction.squeeze(0)
                    .cpu()
                    .clamp(0, 1)
                )

                scheduled_image = TRANSFORM_TO_IMAGE(
                    scheduled_prediction.squeeze(0)
                    .cpu()
                    .clamp(0, 1)
                )

                saved_frames[step] = [
                    actual_image,
                    baseline_image,
                    scheduled_image
                ]

                print(
                    f"Captured step {step} | Action: {action}"
                )

            baseline_input = baseline_prediction.detach()

            scheduled_input = scheduled_prediction.detach()

        if len(saved_frames) != len(CHECKPOINT_STEPS):

            raise RuntimeError(
                "Not all checkpoint frames were captured."
            )

        comparison = create_comparison_image(saved_frames)

        output_path = os.path.join(
            VISUAL_OUTPUT_DIR,
            f"{environment_name.replace('.png', '')}"
            f"_rollout_{ROLLOUT_NUMBER}_comparison.png"
        )

        comparison.save(output_path)

        print("\nComparison saved:")
        print(output_path)

    finally:

        if os.path.exists(temporary_path):

            os.remove(temporary_path)


# ==========================================
# MAIN FUNCTION
# ==========================================

def main():

    os.makedirs(
        VISUAL_OUTPUT_DIR,
        exist_ok=True
    )

    environment_files = get_environment_files()

    if SELECTED_ENVIRONMENT not in environment_files:

        raise FileNotFoundError(
            f"Environment not found: {SELECTED_ENVIRONMENT}"
        )

    environment_index = environment_files.index(
        SELECTED_ENVIRONMENT
    )

    print("\nLoading baseline model...")

    baseline_model = load_model(BASELINE_PATH)

    print("Baseline model loaded.")

    print("\nLoading Scheduled Sampling model...")

    scheduled_model = load_model(SCHEDULED_PATH)

    print("Scheduled Sampling model loaded.")

    visualize_rollout(
        SELECTED_ENVIRONMENT,
        environment_index,
        baseline_model,
        scheduled_model
    )

    print("\n===================================")
    print(" VISUAL COMPARISON COMPLETE")
    print("===================================")


# ==========================================
# PROGRAM ENTRY POINT
# ==========================================

if __name__ == "__main__":

    main()
