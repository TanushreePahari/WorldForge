
import os
import sys
import csv
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# TEACHER-FORCED VS AUTOREGRESSIVE TEST
# CORRECTED POSITION TRACKING
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

BACKEND_DIR = os.path.join(BASE_DIR, "backend")
AI_MODEL_DIR = os.path.join(BASE_DIR, "ai_model")

sys.path.insert(0, BACKEND_DIR)
sys.path.insert(0, AI_MODEL_DIR)

from simulator.engine.world_engine import WorldEngine
from networks.world_model import WorldModel


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = os.path.join(
    BASE_DIR, "checkpoints", "worldforge_model.pth"
)

ENVIRONMENT_PATH = os.path.join(
    BASE_DIR, "data", "environments", "bedroom.png"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "teacher_forcing_comparison"
)

TEMP_PATH = os.path.join(
    OUTPUT_DIR, "_temporary_environment.png"
)

IMAGE_SIZE = 128

ACTIONS = ["E", "W", "D", "D", "S", "A"]

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4
}

DEVICE = torch.device("cpu")

transform = transforms.ToTensor()
to_pil = transforms.ToPILImage()


# ==========================================
# PLAYER POSITION DETECTOR
# ==========================================

def detect_orange_player(image, background):

    current = np.asarray(image).astype(np.int16)
    original = np.asarray(background).astype(np.int16)

    difference = np.abs(current - original)

    changed = np.max(difference, axis=2) > 25

    red = current[:, :, 0]
    green = current[:, :, 1]
    blue = current[:, :, 2]

    mask = (
        changed
        & (red > blue + 35)
        & (red > green + 20)
        & (red > 100)
    )

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)

    components = []

    for y in range(height):
        for x in range(width):

            if not mask[y, x] or visited[y, x]:
                continue

            queue = deque([(x, y)])
            visited[y, x] = True
            points = []

            while queue:

                cx, cy = queue.popleft()
                points.append((cx, cy))

                for dx, dy in [
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1)
                ]:

                    nx = cx + dx
                    ny = cy + dy

                    if (
                        0 <= nx < width
                        and 0 <= ny < height
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    ):

                        visited[ny, nx] = True
                        queue.append((nx, ny))

            if len(points) >= 3:
                components.append(points)

    if not components:
        return None

    largest = max(components, key=len)

    center_x = np.mean([point[0] for point in largest])
    center_y = np.mean([point[1] for point in largest])

    return float(center_x), float(center_y)


# ==========================================
# ERROR CALCULATIONS
# ==========================================

def calculate_mae(predicted, actual):

    predicted_array = (
        np.asarray(predicted).astype(np.float32) / 255.0
    )

    actual_array = (
        np.asarray(actual).astype(np.float32) / 255.0
    )

    return float(
        np.mean(np.abs(predicted_array - actual_array))
    )


def calculate_position_error(predicted, actual):

    if predicted is None:
        return None

    return float(
        np.sqrt(
            (predicted[0] - actual[0]) ** 2
            +
            (predicted[1] - actual[1]) ** 2
        )
    )


# ==========================================
# MODEL PREDICTION
# ==========================================

def predict_frame(model, input_frame, action):

    input_tensor = transform(
        input_frame
    ).unsqueeze(0).to(DEVICE)

    action_tensor = torch.tensor(
        [ACTION_TO_INDEX[action]],
        dtype=torch.long
    ).to(DEVICE)

    with torch.inference_mode():

        prediction = model(
            input_tensor,
            action_tensor
        )

    return to_pil(
        prediction.squeeze(0).cpu()
    ).convert("RGB")


# ==========================================
# MAIN TEST
# ==========================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n==============================================")
    print(" TEACHER-FORCED VS AUTOREGRESSIVE TEST")
    print(" CORRECTED POSITION TRACKING")
    print("==============================================")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not os.path.exists(ENVIRONMENT_PATH):
        raise FileNotFoundError(
            f"Environment image not found: {ENVIRONMENT_PATH}"
        )

    # ======================================
    # LOAD MODEL
    # ======================================

    model = WorldModel().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("\nModel loaded successfully!")

    # ======================================
    # PREPARE ENVIRONMENT
    # ======================================

    with Image.open(ENVIRONMENT_PATH) as image:

        background = image.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

    background.save(TEMP_PATH)

    try:

        engine = WorldEngine(TEMP_PATH)

        # Initial frame and actual position.
        actual_frames = [engine.reset()]

        actual_positions = [
            (engine.position_x, engine.position_y)
        ]

        # ==================================
        # GENERATE ACTUAL SEQUENCE
        # ==================================

        for action in ACTIONS:

            next_frame = engine.process_action(action)

            actual_frames.append(next_frame)

            actual_positions.append(
                (engine.position_x, engine.position_y)
            )

        teacher_predictions = []
        autoregressive_predictions = []

        autoregressive_input = actual_frames[0].copy()

        results = []

        # ==================================
        # COMPARE BOTH PREDICTION METHODS
        # ==================================

        print("\nActions:", ACTIONS)
        print("\nCOMPARISON RESULTS\n")

        for index, action in enumerate(ACTIONS):

            actual_next = actual_frames[index + 1]

            actual_position = actual_positions[index + 1]

            # Teacher-forced prediction:
            # Uses actual previous frame.

            teacher_prediction = predict_frame(
                model,
                actual_frames[index],
                action
            )

            teacher_predictions.append(
                teacher_prediction
            )

            # Autoregressive prediction:
            # Uses previous AI prediction.

            autoregressive_prediction = predict_frame(
                model,
                autoregressive_input,
                action
            )

            autoregressive_predictions.append(
                autoregressive_prediction
            )

            autoregressive_input = (
                autoregressive_prediction.copy()
            )

            # ==================================
            # PLAYER DETECTION
            # ==================================

            actual_detected = detect_orange_player(
                actual_next,
                background
            )

            teacher_detected = detect_orange_player(
                teacher_prediction,
                background
            )

            autoregressive_detected = detect_orange_player(
                autoregressive_prediction,
                background
            )

            # ==================================
            # IMAGE MAE
            # ==================================

            teacher_mae = calculate_mae(
                teacher_prediction,
                actual_next
            )

            autoregressive_mae = calculate_mae(
                autoregressive_prediction,
                actual_next
            )

            # ==================================
            # POSITION ERRORS
            # ==================================

            actual_detection_error = calculate_position_error(
                actual_detected,
                actual_position
            )

            teacher_position_error = calculate_position_error(
                teacher_detected,
                actual_position
            )

            autoregressive_position_error = calculate_position_error(
                autoregressive_detected,
                actual_position
            )

            # ==================================
            # SAVE RESULT
            # ==================================

            results.append({

                "step": index + 1,
                "action": action,

                "actual_x": actual_position[0],
                "actual_y": actual_position[1],

                "actual_detector_error": (
                    actual_detection_error
                    if actual_detection_error is not None
                    else ""
                ),

                "teacher_forced_mae": teacher_mae,
                "autoregressive_mae": autoregressive_mae,

                "teacher_position_error": (
                    teacher_position_error
                    if teacher_position_error is not None
                    else ""
                ),

                "autoregressive_position_error": (
                    autoregressive_position_error
                    if autoregressive_position_error is not None
                    else ""
                )

            })

            # ==================================
            # PRINT STEP RESULTS
            # ==================================

            print(
                f"Step {index + 1} | Action: {action}"
            )

            print(
                f"  Actual position: {actual_position}"
            )

            if actual_detection_error is not None:

                print(
                    f"  Actual detector error: "
                    f"{actual_detection_error:.2f} px"
                )

            else:

                print("  Actual marker not detected")

            print(
                f"  Teacher MAE: {teacher_mae:.6f}"
            )

            print(
                f"  Autoregressive MAE: "
                f"{autoregressive_mae:.6f}"
            )

            if teacher_position_error is not None:

                print(
                    f"  Teacher position error: "
                    f"{teacher_position_error:.2f} px"
                )

            else:

                print("  Teacher marker not detected")

            if autoregressive_position_error is not None:

                print(
                    f"  Autoregressive position error: "
                    f"{autoregressive_position_error:.2f} px"
                )

            else:

                print("  Autoregressive marker not detected")

    finally:

        # Always remove temporary environment file.
        if os.path.exists(TEMP_PATH):
            os.remove(TEMP_PATH)

    # ======================================
    # SAVE CSV
    # ======================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "teacher_forcing_comparison.csv"
    )

    if not results:
        raise RuntimeError(
            "No comparison results were generated."
        )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # ======================================
    # SAVE COMPARISON IMAGE
    # ======================================

    comparison = Image.new(
        "RGB",
        (
            IMAGE_SIZE * 3,
            IMAGE_SIZE * len(ACTIONS)
        ),
        (20, 20, 20)
    )

    for index, action in enumerate(ACTIONS):

        y = index * IMAGE_SIZE

        actual_image = actual_frames[index + 1].copy()

        teacher_image = teacher_predictions[index].copy()

        autoregressive_image = (
            autoregressive_predictions[index].copy()
        )

        # Draw actual player position.

        actual_draw = ImageDraw.Draw(actual_image)

        x, py = actual_positions[index + 1]

        actual_draw.ellipse(
            (x - 8, py - 8, x + 8, py + 8),
            outline=(255, 0, 0),
            width=2
        )

        # Draw detected teacher position.

        teacher_draw = ImageDraw.Draw(teacher_image)

        teacher_pos = detect_orange_player(
            teacher_image,
            background
        )

        if teacher_pos is not None:

            x, py = teacher_pos

            teacher_draw.ellipse(
                (x - 8, py - 8, x + 8, py + 8),
                outline=(0, 255, 0),
                width=2
            )

        # Draw detected autoregressive position.

        autoregressive_draw = ImageDraw.Draw(
            autoregressive_image
        )

        autoregressive_pos = detect_orange_player(
            autoregressive_image,
            background
        )

        if autoregressive_pos is not None:

            x, py = autoregressive_pos

            autoregressive_draw.ellipse(
                (x - 8, py - 8, x + 8, py + 8),
                outline=(0, 255, 0),
                width=2
            )

        # Paste all three frames.

        comparison.paste(
            actual_image,
            (0, y)
        )

        comparison.paste(
            teacher_image,
            (IMAGE_SIZE, y)
        )

        comparison.paste(
            autoregressive_image,
            (IMAGE_SIZE * 2, y)
        )

        draw = ImageDraw.Draw(comparison)

        draw.text(
            (5, y + 3),
            f"Actual {index + 1} ({action})",
            fill=(255, 255, 255)
        )

        draw.text(
            (IMAGE_SIZE + 5, y + 3),
            "Teacher-forced",
            fill=(255, 255, 255)
        )

        draw.text(
            (IMAGE_SIZE * 2 + 5, y + 3),
            "Autoregressive",
            fill=(255, 255, 255)
        )

    image_path = os.path.join(
        OUTPUT_DIR,
        "teacher_forcing_comparison.png"
    )

    comparison.save(image_path)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    teacher_maes = [
        row["teacher_forced_mae"]
        for row in results
    ]

    autoregressive_maes = [
        row["autoregressive_mae"]
        for row in results
    ]

    teacher_errors = [
        row["teacher_position_error"]
        for row in results
        if row["teacher_position_error"] != ""
    ]

    autoregressive_errors = [
        row["autoregressive_position_error"]
        for row in results
        if row["autoregressive_position_error"] != ""
    ]

    print("\n==============================================")
    print(" FINAL COMPARISON SUMMARY")
    print("==============================================")

    print(
        f"Average Teacher-forced MAE: "
        f"{np.mean(teacher_maes):.6f}"
    )

    print(
        f"Average Autoregressive MAE: "
        f"{np.mean(autoregressive_maes):.6f}"
    )

    if teacher_errors:

        print(
            f"Average Teacher position error: "
            f"{np.mean(teacher_errors):.2f} pixels"
        )

    else:

        print("No teacher player positions detected.")

    if autoregressive_errors:

        print(
            f"Average Autoregressive position error: "
            f"{np.mean(autoregressive_errors):.2f} pixels"
        )

    else:

        print("No autoregressive player positions detected.")

    print("\nCSV saved:", csv_path)
    print("Comparison image saved:", image_path)

    print("\nCorrected test completed successfully!")


if __name__ == "__main__":
    main()
