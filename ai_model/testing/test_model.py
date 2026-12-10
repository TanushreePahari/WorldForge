
import os
import sys
import glob

import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE MULTI-ENVIRONMENT TESTING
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
    BASE_DIR, "checkpoints", "worldforge_model.pth"
)

ENVIRONMENT_DIR = os.path.join(
    BASE_DIR, "data", "environments"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")

ACTIONS = ["W", "A", "S", "D", "E"]

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4,
}

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ==========================================
# MAIN TEST
# ==========================================

def test_model():

    print("\n===================================")
    print(" WORLDFORGE MULTI-ENVIRONMENT TEST")
    print("===================================\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    environment_files = sorted(
        glob.glob(os.path.join(ENVIRONMENT_DIR, "*.png"))
    )

    if not environment_files:
        raise FileNotFoundError(
            f"No PNG environments found in: {ENVIRONMENT_DIR}"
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

    print("Trained model loaded successfully!")
    print("Environments found:", len(environment_files))
    print("Actions per environment:", len(ACTIONS))

    all_results = []

    temporary_path = os.path.join(
        OUTPUT_DIR, "_test_environment.png"
    )

    # ======================================
    # TEST EACH ENVIRONMENT
    # ======================================

    for environment_path in environment_files:

        environment_name = os.path.basename(environment_path)

        print("\n-----------------------------------")
        print("Environment:", environment_name)
        print("-----------------------------------")

        with Image.open(environment_path) as source:
            environment_image = source.convert(
                "RGB"
            ).resize((IMAGE_SIZE, IMAGE_SIZE))

        environment_image.save(temporary_path)

        engine = WorldEngine(temporary_path)

        environment_results = []

        # Test all five actions.
        for action_name in ACTIONS:

            engine.reset()

            input_image = engine.current_image.copy()

            actual_frame = engine.process_action(
                action_name
            )

            input_tensor = transform(
                input_image
            ).unsqueeze(0).to(DEVICE)

            action_tensor = torch.tensor(
                [ACTION_TO_INDEX[action_name]],
                dtype=torch.long
            ).to(DEVICE)

            with torch.inference_mode():
                prediction = model(
                    input_tensor,
                    action_tensor
                )

            predicted_tensor = prediction.squeeze(0).cpu()

            predicted_image = transforms.ToPILImage()(
                predicted_tensor
            )

            actual_tensor = transform(
                actual_frame
            ).unsqueeze(0)

            mae = torch.mean(
                torch.abs(
                    predicted_tensor.unsqueeze(0) - actual_tensor
                )
            ).item()

            result = {
                "environment": environment_name,
                "action": action_name,
                "mae": mae,
                "input": input_image,
                "actual": actual_frame.copy(),
                "predicted": predicted_image
            }

            environment_results.append(result)
            all_results.append(result)

            print(
                f"Action {action_name}: MAE = {mae:.6f}"
            )

        # ==================================
        # SAVE ENVIRONMENT COMPARISON
        # ==================================

        label_height = 24
        row_height = IMAGE_SIZE + label_height

        comparison = Image.new(
            "RGB",
            (IMAGE_SIZE * 3, row_height * len(ACTIONS)),
            "black"
        )

        draw = ImageDraw.Draw(comparison)

        for index, result in enumerate(environment_results):

            y = index * row_height

            comparison.paste(
                result["input"],
                (0, y + label_height)
            )

            comparison.paste(
                result["actual"],
                (IMAGE_SIZE, y + label_height)
            )

            comparison.paste(
                result["predicted"],
                (IMAGE_SIZE * 2, y + label_height)
            )

            draw.text(
                (5, y + 5),
                f"{result['action']} | MAE: {result['mae']:.6f}",
                fill="white"
            )

        safe_name = os.path.splitext(environment_name)[0]

        comparison_path = os.path.join(
            OUTPUT_DIR,
            f"{safe_name}_all_actions_comparison.png"
        )

        comparison.save(comparison_path)

        print("Comparison saved:", comparison_path)

        env_average = sum(
            result["mae"] for result in environment_results
        ) / len(environment_results)

        print("Environment average MAE:", round(env_average, 6))

    # ======================================
    # FINAL SUMMARY
    # ======================================

    overall_average = sum(
        result["mae"] for result in all_results
    ) / len(all_results)

    print("\n===================================")
    print(" WORLDFORGE FINAL TEST SUMMARY")
    print("===================================")

    print("Total environments:", len(environment_files))
    print("Total actions:", len(ACTIONS))
    print("Total tests:", len(all_results))

    print("\nIndividual results:")

    for result in all_results:
        print(
            f"{result['environment']} | "
            f"{result['action']} | "
            f"MAE: {result['mae']:.6f}"
        )

    print("\nOverall Average MAE:", round(overall_average, 6))

    print("\n===================================")
    print(" MULTI-ENVIRONMENT TEST COMPLETED")
    print("===================================")

    if os.path.exists(temporary_path):
        os.remove(temporary_path)


if __name__ == "__main__":
    test_model()
