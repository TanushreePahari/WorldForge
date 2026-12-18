
import os
import sys
import csv
from collections import deque

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE PLAYER TRACKING TEST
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
    BASE_DIR, "outputs", "player_tracking"
)

TEMP_PATH = os.path.join(
    OUTPUT_DIR, "_temporary_environment.png"
)

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")

ACTIONS = ["W", "D", "D", "S", "A", "E", "W", "W"]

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
# PLAYER DETECTION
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

    height, width = mask.shape

    visited = np.zeros(
        mask.shape,
        dtype=bool
    )

    best_component = []

    # Find connected regions.
    for y, x in np.argwhere(mask):

        if visited[y, x]:
            continue

        queue = deque([(int(y), int(x))])

        visited[y, x] = True

        component = []

        while queue:

            cy, cx = queue.popleft()

            component.append((cx, cy))

            neighbors = [
                (cy - 1, cx),
                (cy + 1, cx),
                (cy, cx - 1),
                (cy, cx + 1)
            ]

            for ny, nx in neighbors:

                if (
                    0 <= ny < height
                    and 0 <= nx < width
                    and mask[ny, nx]
                    and not visited[ny, nx]
                ):

                    visited[ny, nx] = True

                    queue.append((ny, nx))

        if len(component) > len(best_component):
            best_component = component

    if not best_component:
        return None

    x_center = sum(
        point[0] for point in best_component
    ) / len(best_component)

    y_center = sum(
        point[1] for point in best_component
    ) / len(best_component)

    return round(x_center, 2), round(y_center, 2)


# ==========================================
# POSITION ERROR
# ==========================================

def calculate_position_error(position_a, position_b):

    if position_a is None or position_b is None:
        return None

    dx = position_a[0] - position_b[0]
    dy = position_a[1] - position_b[1]

    return float((dx ** 2 + dy ** 2) ** 0.5)


# ==========================================
# MAIN TEST
# ==========================================

def test_player_tracking():

    print("\n===================================")
    print(" WORLDFORGE PLAYER TRACKING TEST")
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

    if not ACTIONS:
        raise RuntimeError("No actions configured for tracking test.")

    for action in ACTIONS:
        if action not in ACTION_TO_INDEX:
            raise ValueError(f"Unsupported action: {action}")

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

        current_frame = engine.reset().copy()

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
        print("Actions:", ACTIONS)

        # ==================================
        # INITIAL DETECTOR VALIDATION
        # ==================================

        initial_position = (
            engine.position_x,
            engine.position_y
        )

        initial_detected = detect_player_position(
            current_frame,
            environment,
            engine.interaction_active
        )

        initial_error = calculate_position_error(
            initial_detected,
            initial_position
        )

        print("\nINITIAL DETECTOR CHECK")

        print("Engine position:", initial_position)
        print("Detected position:", initial_detected)

        if initial_error is not None:

            print(
                f"Initial detector error: {initial_error:.2f} pixels"
            )

        else:

            print("WARNING: Initial marker not detected!")

        results = []

        actual_frames = []
        predicted_frames = []

        # ==================================
        # AUTOREGRESSIVE TRACKING
        # ==================================

        print("\nAUTOREGRESSIVE TRACKING RESULTS\n")

        for step, action in enumerate(ACTIONS, start=1):

            # Prepare model input.
            input_tensor = transform(
                current_frame
            ).unsqueeze(0).to(DEVICE)

            action_tensor = torch.tensor(
                [ACTION_TO_INDEX[action]],
                dtype=torch.long
            ).to(DEVICE)

            # Generate AI prediction.
            with torch.inference_mode():

                prediction = model(
                    input_tensor,
                    action_tensor
                )

            predicted_frame = to_pil(
                prediction.squeeze(0).cpu()
            ).convert("RGB")

            # Update actual simulation.
            actual_frame = engine.process_action(action)

            actual_position = (
                engine.position_x,
                engine.position_y
            )

            interaction_active = engine.interaction_active

            # Detect actual marker.
            actual_detected = detect_player_position(
                actual_frame,
                environment,
                interaction_active
            )

            # Detect AI marker.
            predicted_detected = detect_player_position(
                predicted_frame,
                environment,
                interaction_active
            )

            # Calculate errors.
            detector_error = calculate_position_error(
                actual_detected,
                actual_position
            )

            position_error = calculate_position_error(
                predicted_detected,
                actual_position
            )

            # ==================================
            # STORE RESULTS
            # ==================================

            results.append({

                "step": step,
                "action": action,

                "engine_x": actual_position[0],
                "engine_y": actual_position[1],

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

                "position_error": (
                    round(position_error, 2)
                    if position_error is not None
                    else ""
                )

            })

            actual_frames.append(actual_frame.copy())
            predicted_frames.append(predicted_frame.copy())

            # ==================================
            # PRINT RESULTS
            # ==================================

            print(f"Step {step} | Action: {action}")

            print("  Engine position:", actual_position)
            print("  Actual detected:", actual_detected)
            print("  AI predicted:", predicted_detected)

            if detector_error is not None:
                print(f"  Detector error: {detector_error:.2f} pixels")
            else:
                print("  Detector error: Marker not detected")

            if position_error is not None:
                print(f"  AI position error: {position_error:.2f} pixels")
            else:
                print("  AI position error: Marker not detected")

            print()

            # Feed AI prediction into next step.
            current_frame = predicted_frame.copy()

        # ==================================
        # SAVE CSV RESULTS
        # ==================================

        csv_path = os.path.join(
            OUTPUT_DIR,
            "player_tracking_results.csv"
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
        # CREATE COMPARISON IMAGE
        # ==================================

        tracking_image = Image.new(
            "RGB",
            (
                IMAGE_SIZE * 2,
                IMAGE_SIZE * len(ACTIONS)
            ),
            "black"
        )

        draw = ImageDraw.Draw(tracking_image)

        for index, result in enumerate(results):

            y_offset = index * IMAGE_SIZE

            actual_frame = actual_frames[index]
            predicted_frame = predicted_frames[index]

            tracking_image.paste(
                actual_frame,
                (0, y_offset)
            )

            tracking_image.paste(
                predicted_frame,
                (IMAGE_SIZE, y_offset)
            )

            # Actual engine position: RED.
            ax = result["engine_x"]
            ay = result["engine_y"] + y_offset

            draw.ellipse(
                (
                    ax - 5,
                    ay - 5,
                    ax + 5,
                    ay + 5
                ),
                outline="red",
                width=2
            )

            # AI predicted position: GREEN.
            if result["predicted_detected"]:

                px = result["predicted_x"] + IMAGE_SIZE
                py = result["predicted_y"] + y_offset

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

                draw.line(
                    (ax, ay, px, py),
                    fill="yellow",
                    width=2
                )

            draw.text(
                (5, y_offset + 5),
                f"Actual | Step {result['step']} | {result['action']}",
                fill="white"
            )

            draw.text(
                (IMAGE_SIZE + 5, y_offset + 5),
                "AI Prediction",
                fill="white"
            )

        image_path = os.path.join(
            OUTPUT_DIR,
            "player_tracking_comparison.png"
        )

        tracking_image.save(image_path)

        # ==================================
        # FINAL STATISTICS
        # ==================================

        detector_errors = [
            result["detector_error"]
            for result in results
            if result["detector_error"] != ""
        ]

        ai_errors = [
            result["position_error"]
            for result in results
            if result["position_error"] != ""
        ]

        actual_detections = sum(
            result["actual_detected"]
            for result in results
        )

        ai_detections = sum(
            result["predicted_detected"]
            for result in results
        )

        print("\n===================================")
        print(" FINAL PLAYER TRACKING RESULTS")
        print("===================================")

        print("Total steps:", len(results))

        print(
            "Actual markers detected:",
            actual_detections,
            "/",
            len(results)
        )

        print(
            "AI markers detected:",
            ai_detections,
            "/",
            len(results)
        )

        if detector_errors:

            print(
                "Average detector error: "
                f"{sum(detector_errors) / len(detector_errors):.2f} pixels"
            )

        if ai_errors:

            print(
                "Average AI position error: "
                f"{sum(ai_errors) / len(ai_errors):.2f} pixels"
            )

        else:

            print("No AI player markers detected.")

        print("\nCSV:", csv_path)
        print("Image:", image_path)

        print("\nPlayer tracking test completed!")

    finally:

        if os.path.exists(TEMP_PATH):
            os.remove(TEMP_PATH)


if __name__ == "__main__":
    test_player_tracking()
