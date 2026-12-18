
import os
import sys
import csv

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE ONE-STEP TRACKING TEST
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

from networks.world_model import WorldModel
from simulator.engine.world_engine import WorldEngine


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
    BASE_DIR, "outputs", "one_step_tracking"
)

TEMP_PATH = os.path.join(
    OUTPUT_DIR, "_temporary_environment.png"
)

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")

ACTIONS = ["W", "A", "S", "D", "E"]

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4
}

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

to_pil = transforms.ToPILImage()


# ==========================================
# PLAYER DETECTOR
# ==========================================

def detect_player_position(image, background, interaction_active):

    current = np.asarray(
        image.convert("RGB")
    ).astype(np.int16)

    original = np.asarray(
        background.convert("RGB")
    ).astype(np.int16)

    difference = np.abs(current - original)

    changed = np.max(difference, axis=2) > 35

    red = current[:, :, 0]
    green = current[:, :, 1]
    blue = current[:, :, 2]

    if interaction_active:

        color_mask = (
            (red > blue + 35)
            & (red > green + 20)
            & (red > 100)
        )

    else:

        color_mask = (
            (blue > red + 35)
            & (blue > green + 20)
            & (blue > 100)
        )

    mask = changed & color_mask

    ys, xs = np.where(mask)

    if len(xs) == 0:
        return None

    x_center = float(np.mean(xs))
    y_center = float(np.mean(ys))

    return round(x_center, 2), round(y_center, 2)


# ==========================================
# POSITION ERROR
# ==========================================

def calculate_position_error(predicted, actual):

    if predicted is None or actual is None:
        return None

    dx = predicted[0] - actual[0]
    dy = predicted[1] - actual[1]

    return float((dx ** 2 + dy ** 2) ** 0.5)


# ==========================================
# MAIN TEST
# ==========================================

def test_one_step_tracking():

    print("\n===================================")
    print(" WORLDFORGE ONE-STEP TRACKING TEST")
    print("===================================\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not os.path.exists(ENVIRONMENT_PATH):
        raise FileNotFoundError(
            f"Environment image not found: {ENVIRONMENT_PATH}"
        )

    try:

        # ==================================
        # LOAD ENVIRONMENT
        # ==================================

        with Image.open(ENVIRONMENT_PATH) as source:

            environment = source.convert(
                "RGB"
            ).resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

        environment.save(TEMP_PATH)

        # ==================================
        # INITIALIZE ENGINE
        # ==================================

        engine = WorldEngine(TEMP_PATH)

        # ==================================
        # LOAD MODEL
        # ==================================

        model = WorldModel().to(DEVICE)

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(checkpoint)
        model.eval()

        print("Model loaded successfully!")
        print("Environment: bedroom.png")
        print("Testing actions:", ACTIONS)

        results = []
        comparison_images = []

        # ==================================
        # TEST EACH ACTION INDEPENDENTLY
        # ==================================

        for action in ACTIONS:

            print(f"\nTesting action: {action}")

            # Reset engine before every action.
            actual_input = engine.reset().copy()

            input_position = (
                engine.position_x,
                engine.position_y
            )

            # ==================================
            # AI PREDICTION
            # ==================================

            input_tensor = transform(
                actual_input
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

            predicted_frame = to_pil(
                prediction.squeeze(0).cpu()
            ).convert("RGB")

            # ==================================
            # ACTUAL ENGINE OUTPUT
            # ==================================

            actual_target = engine.process_action(action)

            actual_position = (
                engine.position_x,
                engine.position_y
            )

            actual_interaction = engine.interaction_active

            # ==================================
            # DETECT PLAYER MARKERS
            # ==================================

            actual_detected = detect_player_position(
                actual_target,
                environment,
                actual_interaction
            )

            predicted_detected = detect_player_position(
                predicted_frame,
                environment,
                actual_interaction
            )

            # ==================================
            # CALCULATE ERRORS
            # ==================================

            detector_error = calculate_position_error(
                actual_detected,
                actual_position
            )

            ai_error = calculate_position_error(
                predicted_detected,
                actual_position
            )

            # ==================================
            # STORE RESULTS
            # ==================================

            results.append({

                "action": action,

                "input_x": input_position[0],
                "input_y": input_position[1],

                "actual_x": actual_position[0],
                "actual_y": actual_position[1],

                "actual_detected": actual_detected is not None,

                "predicted_detected": predicted_detected is not None,

                "actual_detected_x": (
                    actual_detected[0]
                    if actual_detected is not None
                    else ""
                ),

                "actual_detected_y": (
                    actual_detected[1]
                    if actual_detected is not None
                    else ""
                ),

                "predicted_x": (
                    predicted_detected[0]
                    if predicted_detected is not None
                    else ""
                ),

                "predicted_y": (
                    predicted_detected[1]
                    if predicted_detected is not None
                    else ""
                ),

                "detector_error": (
                    round(detector_error, 2)
                    if detector_error is not None
                    else ""
                ),

                "ai_position_error": (
                    round(ai_error, 2)
                    if ai_error is not None
                    else ""
                )

            })

            comparison_images.append((
                action,
                actual_target.copy(),
                predicted_frame.copy(),
                actual_position,
                predicted_detected
            ))

            # ==================================
            # PRINT RESULTS
            # ==================================

            print("Input position:", input_position)
            print("Actual position:", actual_position)
            print("Actual detected:", actual_detected)
            print("AI predicted:", predicted_detected)

            if detector_error is not None:
                print(
                    f"Detector error: {detector_error:.2f} pixels"
                )
            else:
                print("Detector error: Marker not detected")

            if ai_error is not None:
                print(
                    f"AI position error: {ai_error:.2f} pixels"
                )
            else:
                print("AI position error: Marker not detected")

        # ==================================
        # SAVE CSV
        # ==================================

        csv_path = os.path.join(
            OUTPUT_DIR,
            "one_step_tracking_results.csv"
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

        # ==================================
        # SAVE COMPARISON IMAGE
        # ==================================

        comparison = Image.new(
            "RGB",
            (
                IMAGE_SIZE * 2,
                IMAGE_SIZE * len(ACTIONS)
            ),
            "black"
        )

        draw = ImageDraw.Draw(comparison)

        for index, item in enumerate(comparison_images):

            action, actual, predicted, actual_pos, predicted_pos = item

            y_offset = index * IMAGE_SIZE

            comparison.paste(
                actual,
                (0, y_offset)
            )

            comparison.paste(
                predicted,
                (IMAGE_SIZE, y_offset)
            )

            # Actual position marker.
            ax, ay = actual_pos

            draw.ellipse(
                (
                    ax - 5,
                    ay + y_offset - 5,
                    ax + 5,
                    ay + y_offset + 5
                ),
                outline="red",
                width=2
            )

            # Predicted position marker.
            if predicted_pos is not None:

                px = predicted_pos[0] + IMAGE_SIZE
                py = predicted_pos[1] + y_offset

                draw.ellipse(
                    (
                        px - 5,
                        py - 5,
                        px + 5,
                        py + 5
                    ),
                    outline="lime",
                    width=2
                )

            draw.text(
                (5, y_offset + 5),
                f"Actual - {action}",
                fill="white"
            )

            draw.text(
                (IMAGE_SIZE + 5, y_offset + 5),
                f"AI Prediction - {action}",
                fill="white"
            )

        image_path = os.path.join(
            OUTPUT_DIR,
            "one_step_tracking_comparison.png"
        )

        comparison.save(image_path)

        # ==================================
        # FINAL SUMMARY
        # ==================================

        valid_errors = [
            result["ai_position_error"]
            for result in results
            if result["ai_position_error"] != ""
        ]

        successful = sum(
            result["predicted_detected"]
            for result in results
        )

        actual_detections = sum(
            result["actual_detected"]
            for result in results
        )

        print("\n===================================")
        print(" ONE-STEP TRACKING SUMMARY")
        print("===================================")

        print("Total actions tested:", len(results))

        print(
            "Actual marker detections:",
            actual_detections,
            "/",
            len(results)
        )

        print(
            "Successful AI detections:",
            successful,
            "/",
            len(results)
        )

        if valid_errors:

            average_error = sum(valid_errors) / len(valid_errors)

            print(
                f"Average AI position error: {average_error:.2f} pixels"
            )

        else:

            print("No AI player markers detected.")

        print("\nCSV:", csv_path)
        print("Image:", image_path)

        print("\nOne-step tracking test completed!")

    finally:

        if os.path.exists(TEMP_PATH):
            os.remove(TEMP_PATH)


if __name__ == "__main__":
    test_one_step_tracking()
