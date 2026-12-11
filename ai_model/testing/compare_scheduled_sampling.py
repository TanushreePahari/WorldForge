
import os
import sys
import csv
from glob import glob
from collections import deque

import torch
import numpy as np

from PIL import Image, ImageDraw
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

CHECKPOINT_DIR = os.path.join(
    BASE_DIR, "checkpoints"
)

BASELINE_PATH = os.path.join(
    CHECKPOINT_DIR, "worldforge_model.pth"
)

SCHEDULED_PATH = os.path.join(
    CHECKPOINT_DIR,
    "worldforge_model_scheduled_sampling.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "scheduled_sampling_comparison"
)

TEMP_ENVIRONMENT_PATH = os.path.join(
    OUTPUT_DIR,
    "_temporary_128_environment.png"
)

IMAGE_SIZE = 128

DEVICE = torch.device("cpu")

ACTIONS_SEQUENCES = [
    ["W", "D", "D", "S", "A", "E", "W", "W"],
    ["E", "W", "D", "D", "S", "A"]
]

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4
}

TRANSFORM = transforms.ToTensor()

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
# DETECT PLAYER POSITION
# ==========================================

def detect_player_position(image, background):

    current = np.asarray(
        image.convert("RGB"),
        dtype=np.int16
    )

    original = np.asarray(
        background.convert("RGB"),
        dtype=np.int16
    )

    difference = np.max(
        np.abs(current - original),
        axis=2
    )

    changed = difference > 25

    red = current[:, :, 0]
    green = current[:, :, 1]
    blue = current[:, :, 2]

    blue_mask = (
        (blue > red + 30)
        & (blue > green + 20)
        & (blue > 100)
    )

    orange_mask = (
        (red > blue + 30)
        & (red > green + 20)
        & (red > 100)
    )

    mask = changed & (blue_mask | orange_mask)

    height, width = mask.shape

    visited = np.zeros_like(mask, dtype=bool)

    largest_component = []

    for y in range(height):

        for x in range(width):

            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque([(x, y)])
            visited[y, x] = True

            component = []

            while queue:

                px, py = queue.popleft()
                component.append((px, py))

                for nx, ny in (
                    (px - 1, py),
                    (px + 1, py),
                    (px, py - 1),
                    (px, py + 1)
                ):

                    if (
                        0 <= nx < width
                        and 0 <= ny < height
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    ):

                        visited[ny, nx] = True
                        queue.append((nx, ny))

            if len(component) > len(largest_component):
                largest_component = component

    if not largest_component:
        return None

    coordinates = np.array(largest_component)

    center_x = float(np.mean(coordinates[:, 0]))
    center_y = float(np.mean(coordinates[:, 1]))

    return center_x, center_y


# ==========================================
# CONVERT TENSOR TO IMAGE
# ==========================================

def tensor_to_image(tensor):

    array = (
        tensor.detach()
        .squeeze(0)
        .cpu()
        .clamp(0, 1)
        .numpy()
        * 255
    )

    array = array.transpose(1, 2, 0).astype(np.uint8)

    return Image.fromarray(array)


# ==========================================
# RUN ONE AUTOREGRESSIVE MODEL
# ==========================================

def run_model(model, initial_frame, actions, actual_frames):

    current_input = TRANSFORM(
        initial_frame
    ).unsqueeze(0).to(DEVICE)

    results = []

    with torch.inference_mode():

        for step, action in enumerate(actions):

            action_index = ACTION_TO_INDEX[action]

            action_tensor = torch.tensor(
                [action_index],
                dtype=torch.long,
                device=DEVICE
            )

            prediction = model(
                current_input,
                action_tensor
            )

            predicted_image = tensor_to_image(
                prediction
            )

            actual_image = actual_frames[step]

            actual_tensor = TRANSFORM(
                actual_image
            ).unsqueeze(0).to(DEVICE)

            mae = torch.mean(
                torch.abs(
                    prediction - actual_tensor
                )
            ).item()

            results.append({
                "image": predicted_image,
                "mae": mae
            })

            # Feed prediction into the next step.
            current_input = prediction.detach()

    return results


# ==========================================
# CREATE COMPARISON IMAGE
# ==========================================

def save_comparison_image(
    environment_name,
    sequence_number,
    actions,
    actual_frames,
    baseline_results,
    scheduled_results
):

    label_height = 22
    image_height = IMAGE_SIZE + label_height

    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE * 3, image_height * len(actions)),
        (20, 25, 35)
    )

    draw = ImageDraw.Draw(canvas)

    for step, action in enumerate(actions):

        y = step * image_height

        images = [
            actual_frames[step],
            baseline_results[step]["image"],
            scheduled_results[step]["image"]
        ]

        labels = [
            f"Actual - {action}",
            f"Baseline - MAE {baseline_results[step]['mae']:.4f}",
            f"Scheduled - MAE {scheduled_results[step]['mae']:.4f}"
        ]

        for column, (image, label) in enumerate(
            zip(images, labels)
        ):

            x = column * IMAGE_SIZE

            canvas.paste(image, (x, y))

            draw.text(
                (x + 3, y + IMAGE_SIZE + 3),
                label,
                fill=(255, 255, 255)
            )

    filename = (
        f"{os.path.splitext(environment_name)[0]}"
        f"_sequence_{sequence_number}.png"
    )

    canvas.save(
        os.path.join(OUTPUT_DIR, filename)
    )


# ==========================================
# CALCULATE POSITION ERROR
# ==========================================

def calculate_position_error(predicted_position, actual_position):

    if predicted_position is None:
        return None

    predicted_x, predicted_y = predicted_position
    actual_x, actual_y = actual_position

    return float(
        np.sqrt(
            (predicted_x - actual_x) ** 2
            +
            (predicted_y - actual_y) ** 2
        )
    )


# ==========================================
# MAIN COMPARISON
# ==========================================

def main():

    print("\n===================================")
    print(" WORLDFORGE MODEL COMPARISON")
    print(" BASELINE VS SCHEDULED SAMPLING")
    print("===================================\n")

    print("Device:", DEVICE)
    print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)

    baseline_model = load_model(BASELINE_PATH)
    scheduled_model = load_model(SCHEDULED_PATH)

    print("Baseline model loaded!")
    print("Scheduled Sampling model loaded!")

    environment_paths = sorted(
        path
        for extension in ("*.png", "*.jpg", "*.jpeg")
        for path in glob(
            os.path.join(ENVIRONMENT_DIR, extension)
        )
    )

    if not environment_paths:
        raise FileNotFoundError(
            "No environment images found."
        )

    all_results = []
    rollout_count = 0

    try:

        for environment_path in environment_paths:

            environment_name = os.path.basename(
                environment_path
            )

            print("\nEnvironment:", environment_name)

            original = Image.open(
                environment_path
            ).convert("RGB")

            background = original.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            # Save resized image and initialize the engine
            # directly at the same resolution used in training.
            background.save(TEMP_ENVIRONMENT_PATH)

            for sequence_number, actions in enumerate(
                ACTIONS_SEQUENCES,
                start=1
            ):

                engine = WorldEngine(
                    TEMP_ENVIRONMENT_PATH
                )

                engine.reset()

                # Correct initial frame includes the player marker.
                initial_frame = engine.generate_frame().copy()

                actual_frames = []
                actual_positions = []

                # Generate the real sequence.
                for action in actions:

                    actual_frame = engine.process_action(
                        action
                    )

                    actual_frames.append(
                        actual_frame.copy()
                    )

                    actual_positions.append((
                        engine.position_x,
                        engine.position_y
                    ))

                # Both models start from the exact same frame.
                baseline_results = run_model(
                    baseline_model,
                    initial_frame,
                    actions,
                    actual_frames
                )

                scheduled_results = run_model(
                    scheduled_model,
                    initial_frame,
                    actions,
                    actual_frames
                )

                actual_detector_errors = []
                baseline_position_errors = []
                scheduled_position_errors = []

                for step, action in enumerate(actions):

                    actual_position = actual_positions[step]

                    # ----------------------------------
                    # ACTUAL ENGINE DETECTOR CALIBRATION
                    # ----------------------------------

                    actual_detected_position = detect_player_position(
                        actual_frames[step],
                        background
                    )

                    actual_detector_error = calculate_position_error(
                        actual_detected_position,
                        actual_position
                    )

                    if actual_detector_error is not None:
                        actual_detector_errors.append(
                            actual_detector_error
                        )

                    # ----------------------------------
                    # BASELINE DETECTION
                    # ----------------------------------

                    baseline_position = detect_player_position(
                        baseline_results[step]["image"],
                        background
                    )

                    baseline_error = calculate_position_error(
                        baseline_position,
                        actual_position
                    )

                    if baseline_error is not None:
                        baseline_position_errors.append(
                            baseline_error
                        )

                    # ----------------------------------
                    # SCHEDULED SAMPLING DETECTION
                    # ----------------------------------

                    scheduled_position = detect_player_position(
                        scheduled_results[step]["image"],
                        background
                    )

                    scheduled_error = calculate_position_error(
                        scheduled_position,
                        actual_position
                    )

                    if scheduled_error is not None:
                        scheduled_position_errors.append(
                            scheduled_error
                        )

                    baseline_mae = baseline_results[step]["mae"]
                    scheduled_mae = scheduled_results[step]["mae"]

                    # Save all measurements.
                    all_results.append({
                        "environment": environment_name,
                        "sequence": sequence_number,
                        "step": step + 1,
                        "action": action,

                        "actual_x": actual_position[0],
                        "actual_y": actual_position[1],

                        "actual_detected_x": (
                            actual_detected_position[0]
                            if actual_detected_position is not None
                            else None
                        ),

                        "actual_detected_y": (
                            actual_detected_position[1]
                            if actual_detected_position is not None
                            else None
                        ),

                        "actual_detector_error": actual_detector_error,

                        "baseline_mae": baseline_mae,
                        "scheduled_mae": scheduled_mae,

                        "baseline_position_error": baseline_error,
                        "scheduled_position_error": scheduled_error
                    })

                    # ----------------------------------
                    # STEP OUTPUT
                    # ----------------------------------

                    print(
                        f"\nSequence {sequence_number} | "
                        f"Step {step + 1} | Action {action}"
                    )

                    print(
                        "  Engine position:",
                        actual_position
                    )

                    print(
                        "  Actual detected position:",
                        (
                            tuple(
                                round(value, 2)
                                for value in actual_detected_position
                            )
                            if actual_detected_position is not None
                            else "Not detected"
                        )
                    )

                    print(
                        "  Actual detector error:",
                        (
                            f"{actual_detector_error:.2f} px"
                            if actual_detector_error is not None
                            else "Not detected"
                        )
                    )

                    print(
                        f"  Baseline MAE: {baseline_mae:.6f}"
                    )

                    print(
                        f"  Scheduled MAE: {scheduled_mae:.6f}"
                    )

                    print(
                        "  Baseline position error:",
                        (
                            f"{baseline_error:.2f} px"
                            if baseline_error is not None
                            else "Not detected"
                        )
                    )

                    print(
                        "  Scheduled position error:",
                        (
                            f"{scheduled_error:.2f} px"
                            if scheduled_error is not None
                            else "Not detected"
                        )
                    )

                # Save visual comparison.
                save_comparison_image(
                    environment_name,
                    sequence_number,
                    actions,
                    actual_frames,
                    baseline_results,
                    scheduled_results
                )

                rollout_count += 1

    finally:

        if os.path.exists(TEMP_ENVIRONMENT_PATH):
            os.remove(TEMP_ENVIRONMENT_PATH)

    # ======================================
    # SAVE CSV
    # ======================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "scheduled_sampling_comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(all_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(all_results)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    baseline_maes = [
        row["baseline_mae"]
        for row in all_results
    ]

    scheduled_maes = [
        row["scheduled_mae"]
        for row in all_results
    ]

    actual_detector_errors = [
        row["actual_detector_error"]
        for row in all_results
        if row["actual_detector_error"] is not None
    ]

    baseline_positions = [
        row["baseline_position_error"]
        for row in all_results
        if row["baseline_position_error"] is not None
    ]

    scheduled_positions = [
        row["scheduled_position_error"]
        for row in all_results
        if row["scheduled_position_error"] is not None
    ]

    actual_detection_count = len(actual_detector_errors)
    baseline_detection_count = len(baseline_positions)
    scheduled_detection_count = len(scheduled_positions)

    print("\n===================================")
    print(" FINAL COMPARISON SUMMARY")
    print("===================================")

    print("Environments:", len(environment_paths))
    print("Rollouts:", rollout_count)
    print("Total prediction steps:", len(all_results))

    print("\n--- ACTUAL ENGINE DETECTOR CALIBRATION ---")

    print(
        "Actual detector average error:",
        (
            f"{np.mean(actual_detector_errors):.2f} pixels"
            if actual_detector_errors else "No detections"
        )
    )

    print(
        "Actual engine detections:",
        f"{actual_detection_count}/{len(all_results)}"
    )

    print("\n--- IMAGE PREDICTION COMPARISON ---")

    print(
        "Baseline average MAE:",
        f"{np.mean(baseline_maes):.6f}"
    )

    print(
        "Scheduled average MAE:",
        f"{np.mean(scheduled_maes):.6f}"
    )

    print("\n--- PLAYER POSITION ERRORS ---")

    print(
        "Baseline average position error:",
        (
            f"{np.mean(baseline_positions):.2f} pixels"
            if baseline_positions else "No detections"
        )
    )

    print(
        "Scheduled average position error:",
        (
            f"{np.mean(scheduled_positions):.2f} pixels"
            if scheduled_positions else "No detections"
        )
    )

    print("\n--- DETECTION COUNTS ---")

    print(
        "Baseline player detections:",
        f"{baseline_detection_count}/{len(all_results)}"
    )

    print(
        "Scheduled player detections:",
        f"{scheduled_detection_count}/{len(all_results)}"
    )

    print("\nComparison CSV:", csv_path)
    print("Comparison images:", OUTPUT_DIR)

    print("\nComparison test completed successfully!")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
