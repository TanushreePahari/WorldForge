
import os
import sys
import csv

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE INTERACTION TRACKING TEST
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

ENVIRONMENT_DIR = os.path.join(
    BASE_DIR, "data", "environments"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "interaction_tracking"
)

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")
ACTION_INDEX = 4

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

    return (
        round(float(np.mean(xs)), 2),
        round(float(np.mean(ys)), 2)
    )


# ==========================================
# POSITION ERROR
# ==========================================

def calculate_error(predicted, actual):

    if predicted is None:
        return None

    dx = predicted[0] - actual[0]
    dy = predicted[1] - actual[1]

    return float((dx ** 2 + dy ** 2) ** 0.5)


# ==========================================
# ENVIRONMENT DISCOVERY
# ==========================================

def get_environment_files():

    if not os.path.isdir(ENVIRONMENT_DIR):
        raise FileNotFoundError(
            f"Environment directory not found: {ENVIRONMENT_DIR}"
        )

    environment_files = sorted([
        name for name in os.listdir(ENVIRONMENT_DIR)
        if name.lower().endswith(
            (".png", ".jpg", ".jpeg")
        )
    ])

    if not environment_files:
        raise RuntimeError(
            "No environment images found."
        )

    return environment_files


# ==========================================
# MAIN TEST
# ==========================================

def test_interaction_tracking():

    print("\n===================================")
    print(" WORLDFORGE INTERACTION TRACKING")
    print("===================================\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)

    environment_files = get_environment_files()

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
    print("Environments found:", len(environment_files))

    results = []
    comparison_images = []

    # ==================================
    # TEST EACH ENVIRONMENT
    # ==================================

    for filename in environment_files:

        print(f"\nTesting environment: {filename}")

        environment_path = os.path.join(
            ENVIRONMENT_DIR,
            filename
        )

        temp_path = os.path.join(
            OUTPUT_DIR,
            "_temporary_environment.png"
        )

        try:

            with Image.open(environment_path) as source:

                background = source.convert("RGB").resize(
                    (IMAGE_SIZE, IMAGE_SIZE)
                )

            background.save(temp_path)

            engine = WorldEngine(temp_path)

            # Actual initial frame.
            input_frame = engine.reset().copy()

            input_position = (
                engine.position_x,
                engine.position_y
            )

            input_tensor = transform(
                input_frame
            ).unsqueeze(0).to(DEVICE)

            action_tensor = torch.tensor(
                [ACTION_INDEX],
                dtype=torch.long
            ).to(DEVICE)

            # ==================================
            # AI PREDICTION
            # ==================================

            with torch.inference_mode():

                prediction = model(
                    input_tensor,
                    action_tensor
                )

            predicted_frame = to_pil(
                prediction.squeeze(0).cpu()
            ).convert("RGB")

            # ==================================
            # ACTUAL INTERACTION
            # ==================================

            actual_frame = engine.process_action("E")

            actual_position = (
                engine.position_x,
                engine.position_y
            )

            # ==================================
            # DETECT PLAYER MARKERS
            # ==================================

            actual_detected = detect_player_position(
                actual_frame,
                background,
                True
            )

            predicted_detected = detect_player_position(
                predicted_frame,
                background,
                True
            )

            actual_error = calculate_error(
                actual_detected,
                actual_position
            )

            ai_error = calculate_error(
                predicted_detected,
                actual_position
            )

            # ==================================
            # STORE RESULTS
            # ==================================

            results.append({

                "environment": filename,

                "input_x": input_position[0],
                "input_y": input_position[1],

                "actual_x": actual_position[0],
                "actual_y": actual_position[1],

                "actual_detected": actual_detected is not None,

                "predicted_detected": predicted_detected is not None,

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
                    round(actual_error, 2)
                    if actual_error is not None
                    else ""
                ),

                "ai_position_error": (
                    round(ai_error, 2)
                    if ai_error is not None
                    else ""
                )

            })

            print("Actual position:", actual_position)
            print("Actual detected:", actual_detected)
            print("AI predicted:", predicted_detected)

            if ai_error is not None:
                print(f"AI position error: {ai_error:.2f} pixels")
            else:
                print("AI position error: Marker not detected")

            comparison_images.append((
                filename,
                actual_frame.copy(),
                predicted_frame.copy(),
                actual_position,
                predicted_detected
            ))

        finally:

            if os.path.exists(temp_path):
                os.remove(temp_path)

    # ==================================
    # SAVE CSV
    # ==================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "interaction_tracking_results.csv"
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
            IMAGE_SIZE * len(comparison_images)
        ),
        "black"
    )

    draw = ImageDraw.Draw(comparison)

    for index, item in enumerate(comparison_images):

        filename, actual, predicted, actual_pos, predicted_pos = item

        y_offset = index * IMAGE_SIZE

        comparison.paste(actual, (0, y_offset))
        comparison.paste(predicted, (IMAGE_SIZE, y_offset))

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
            filename,
            fill="white"
        )

        draw.text(
            (IMAGE_SIZE + 5, y_offset + 5),
            "AI Prediction",
            fill="white"
        )

    image_path = os.path.join(
        OUTPUT_DIR,
        "interaction_tracking_comparison.png"
    )

    comparison.save(image_path)

    # ==================================
    # FINAL SUMMARY
    # ==================================

    valid_errors = [
        item["ai_position_error"]
        for item in results
        if item["ai_position_error"] != ""
    ]

    successful = sum(
        item["predicted_detected"]
        for item in results
    )

    actual_detections = sum(
        item["actual_detected"]
        for item in results
    )

    print("\n===================================")
    print(" INTERACTION TRACKING SUMMARY")
    print("===================================")

    print("Environments tested:", len(results))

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

        print(
            "Average AI position error: "
            f"{sum(valid_errors) / len(valid_errors):.2f} pixels"
        )

    else:
        print("No AI player markers detected.")

    print("\nCSV:", csv_path)
    print("Image:", image_path)

    print("\nInteraction tracking test completed!")


if __name__ == "__main__":
    test_interaction_tracking()
