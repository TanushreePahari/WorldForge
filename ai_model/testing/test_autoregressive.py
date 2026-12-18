
import os
import sys
import csv
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE AUTOREGRESSIVE INTERACTION TEST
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
    BASE_DIR, "outputs", "autoregressive_interaction"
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

    orange_mask = (
        changed
        & (red > blue + 35)
        & (red > green + 20)
        & (red > 100)
    )

    height, width = orange_mask.shape
    visited = np.zeros_like(orange_mask, dtype=bool)

    components = []

    for y in range(height):
        for x in range(width):

            if not orange_mask[y, x] or visited[y, x]:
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
                        and orange_mask[ny, nx]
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

    return center_x, center_y


# ==========================================
# MAIN TEST
# ==========================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n======================================")
    print(" WORLDFORGE AUTOREGRESSIVE INTERACTION")
    print("======================================")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)

    if not os.path.exists(ENVIRONMENT_PATH):
        raise FileNotFoundError(ENVIRONMENT_PATH)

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

    print("\nModel loaded successfully!")

    try:

        # ==================================
        # PREPARE ENVIRONMENT
        # ==================================

        with Image.open(ENVIRONMENT_PATH) as source:
            background = source.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )

        background.save(TEMP_PATH)

        engine = WorldEngine(TEMP_PATH)

        actual_frame = engine.reset()

        ai_frame = actual_frame.copy()

        results = []

        comparison = Image.new(
            "RGB",
            (IMAGE_SIZE * 2, IMAGE_SIZE * len(ACTIONS)),
            (20, 20, 20)
        )

        draw = ImageDraw.Draw(comparison)

        print("\nActions:", ACTIONS)
        print("\nAUTOREGRESSIVE RESULTS\n")

        # ==================================
        # AUTOREGRESSIVE PREDICTION
        # ==================================

        for step, action in enumerate(ACTIONS, start=1):

            # Actual environment processes action.
            actual_frame = engine.process_action(action)

            actual_position = (
                engine.position_x,
                engine.position_y
            )

            # AI predicts from previous prediction.
            input_tensor = transform(
                ai_frame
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

            ai_frame = to_pil(
                prediction.squeeze(0).cpu()
            ).convert("RGB")

            # Detect orange player marker.
            predicted_position = detect_orange_player(
                ai_frame,
                background
            )

            if predicted_position is not None:

                error = float(
                    np.sqrt(
                        (predicted_position[0] - actual_position[0]) ** 2
                        +
                        (predicted_position[1] - actual_position[1]) ** 2
                    )
                )

                print(
                    f"Step {step} | Action {action} | "
                    f"Actual: {actual_position} | "
                    f"AI: ({predicted_position[0]:.2f}, "
                    f"{predicted_position[1]:.2f}) | "
                    f"Error: {error:.2f} pixels"
                )

            else:

                error = None

                print(
                    f"Step {step} | Action {action} | "
                    "AI orange marker NOT DETECTED"
                )

            results.append({
                "step": step,
                "action": action,
                "actual_x": actual_position[0],
                "actual_y": actual_position[1],
                "predicted_x": (
                    round(predicted_position[0], 2)
                    if predicted_position is not None
                    else ""
                ),
                "predicted_y": (
                    round(predicted_position[1], 2)
                    if predicted_position is not None
                    else ""
                ),
                "position_error": (
                    round(error, 2)
                    if error is not None
                    else ""
                )
            })

            # ==================================
            # CREATE COMPARISON FRAMES
            # ==================================

            row_y = (step - 1) * IMAGE_SIZE

            actual_display = actual_frame.copy()
            predicted_display = ai_frame.copy()

            actual_draw = ImageDraw.Draw(actual_display)

            actual_draw.ellipse(
                (
                    actual_position[0] - 9,
                    actual_position[1] - 9,
                    actual_position[0] + 9,
                    actual_position[1] + 9
                ),
                outline=(255, 0, 0),
                width=2
            )

            if predicted_position is not None:

                predicted_draw = ImageDraw.Draw(
                    predicted_display
                )

                predicted_draw.ellipse(
                    (
                        predicted_position[0] - 9,
                        predicted_position[1] - 9,
                        predicted_position[0] + 9,
                        predicted_position[1] + 9
                    ),
                    outline=(0, 255, 0),
                    width=2
                )

            comparison.paste(
                actual_display,
                (0, row_y)
            )

            comparison.paste(
                predicted_display,
                (IMAGE_SIZE, row_y)
            )

            draw.text(
                (5, row_y + 3),
                f"Actual - Step {step} ({action})",
                fill=(255, 255, 255)
            )

            draw.text(
                (IMAGE_SIZE + 5, row_y + 3),
                f"AI Prediction - Step {step}",
                fill=(255, 255, 255)
            )

        # ==================================
        # SAVE RESULTS
        # ==================================

        csv_path = os.path.join(
            OUTPUT_DIR,
            "autoregressive_interaction_results.csv"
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

        image_path = os.path.join(
            OUTPUT_DIR,
            "autoregressive_interaction_comparison.png"
        )

        comparison.save(image_path)

        # ==================================
        # FINAL SUMMARY
        # ==================================

        valid_errors = [
            row["position_error"]
            for row in results
            if row["position_error"] != ""
        ]

        print("\n======================================")
        print(" FINAL TEST SUMMARY")
        print("======================================")

        print("Total steps:", len(ACTIONS))
        print(
            "Detected markers:",
            len(valid_errors),
            "/",
            len(ACTIONS)
        )

        if valid_errors:

            average_error = sum(valid_errors) / len(valid_errors)

            print(
                f"Average AI position error: "
                f"{average_error:.2f} pixels"
            )

        else:
            print("No player markers were detected.")

        print("\nCSV saved:", csv_path)
        print("Image saved:", image_path)

        print("\nAutoregressive interaction test completed!")

    finally:

        if os.path.exists(TEMP_PATH):
            os.remove(TEMP_PATH)


if __name__ == "__main__":
    main()
