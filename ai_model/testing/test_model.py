
import os
import sys

import torch
from PIL import Image
from torchvision import transforms


# ==========================================
# WORLDFORGE MODEL TESTING
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

sys.path.insert(0, BASE_DIR)

BACKEND_DIR = os.path.join(BASE_DIR, "backend")
sys.path.insert(0, BACKEND_DIR)

from ai_model.networks.world_model import WorldModel
from simulator.engine.world_engine import WorldEngine


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "checkpoints",
    "worldforge_model.pth"
)

IMAGE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "environments",
    "bedroom.png"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

IMAGE_SIZE = 128

DEVICE = torch.device("cpu")

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4,
}


# ==========================================
# IMAGE TRANSFORMATION
# ==========================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ==========================================
# MODEL TEST
# ==========================================

def test_model():

    print("\n===================================")
    print(" WORLDFORGE MODEL TEST")
    print("===================================\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Check files.
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    if not os.path.exists(IMAGE_PATH):
        raise FileNotFoundError(
            f"Environment image not found: {IMAGE_PATH}"
        )

    # ======================================
    # LOAD TRAINED MODEL
    # ======================================

    model = WorldModel().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)

    model.eval()

    print("Trained model loaded successfully!")

    # ======================================
    # INITIALIZE WORLD ENGINE
    # ======================================

    with Image.open(IMAGE_PATH) as source_image:

        environment_image = source_image.convert(
            "RGB"
        ).resize(
            (IMAGE_SIZE, IMAGE_SIZE)
        )

    temporary_path = os.path.join(
        OUTPUT_DIR,
        "_test_environment.png"
    )

    environment_image.save(temporary_path)

    engine = WorldEngine(temporary_path)

    # Reset engine to initial state.
    engine.reset()

    # ======================================
    # PREPARE INPUT AND ACTUAL TARGET
    # ======================================

    action_name = "W"

    # Same input format used during training.
    input_image = engine.current_image.copy()

    # Generate actual next frame using engine.
    actual_frame = engine.process_action(action_name)

    # Convert input image into tensor.
    input_tensor = transform(
        input_image
    ).unsqueeze(0).to(DEVICE)

    # Convert action into tensor.
    action_tensor = torch.tensor(
        [ACTION_TO_INDEX[action_name]],
        dtype=torch.long
    ).to(DEVICE)

    # ======================================
    # GENERATE AI PREDICTION
    # ======================================

    with torch.no_grad():

        predicted_frame = model(
            input_tensor,
            action_tensor
        )

    predicted_frame = predicted_frame.squeeze(
        0
    ).cpu()

    # ======================================
    # SAVE ALL IMAGES
    # ======================================

    predicted_image = transforms.ToPILImage()(
        predicted_frame
    )

    input_path = os.path.join(
        OUTPUT_DIR,
        "test_input.png"
    )

    actual_path = os.path.join(
        OUTPUT_DIR,
        "actual_engine_frame.png"
    )

    predicted_path = os.path.join(
        OUTPUT_DIR,
        "predicted_frame.png"
    )

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "worldforge_comparison.png"
    )

    input_image.save(input_path)
    actual_frame.save(actual_path)
    predicted_image.save(predicted_path)

    # ======================================
    # CALCULATE PREDICTION ERROR
    # ======================================

    actual_tensor = transform(
        actual_frame
    ).unsqueeze(0)

    mae = torch.mean(
        torch.abs(
            predicted_frame.unsqueeze(0) - actual_tensor
        )
    ).item()

    # ======================================
    # CREATE COMPARISON IMAGE
    # ======================================

    comparison = Image.new(
        "RGB",
        (IMAGE_SIZE * 3, IMAGE_SIZE)
    )

    comparison.paste(input_image, (0, 0))
    comparison.paste(actual_frame, (IMAGE_SIZE, 0))
    comparison.paste(predicted_image, (IMAGE_SIZE * 2, 0))

    comparison.save(comparison_path)

    # Remove temporary image.
    if os.path.exists(temporary_path):
        os.remove(temporary_path)

    # ======================================
    # RESULTS
    # ======================================

    print("\n===================================")
    print(" WORLDFORGE TEST RESULTS")
    print("===================================")

    print("Environment: bedroom.png")
    print("Action:", action_name)

    print("\nInput image:", input_path)
    print("Actual engine frame:", actual_path)
    print("AI prediction:", predicted_path)
    print("Comparison image:", comparison_path)

    print("\nMean Absolute Error:", round(mae, 6))

    print("\n===================================")
    print(" MODEL TEST COMPLETED")
    print("===================================")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    test_model()
