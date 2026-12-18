
import os
import sys
from collections import defaultdict

import torch
from PIL import Image, ImageDraw
from torchvision import transforms


# ==========================================
# WORLDFORGE VALIDATION TEST
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

sys.path.insert(0, BASE_DIR)

from ai_model.networks.world_model import WorldModel
from ai_model.datasets.world_dataset import WorldDataset
from ai_model.training.train import (
    create_dataset_split,
    DATASET_DIR
)


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = os.path.join(
    BASE_DIR, "checkpoints", "worldforge_model.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "validation"
)

DEVICE = torch.device("cpu")

IMAGE_SIZE = 128
LABEL_HEIGHT = 24

to_pil = transforms.ToPILImage()


# ==========================================
# VALIDATION
# ==========================================

def test_validation():

    print("\n===================================")
    print(" WORLDFORGE VALIDATION TEST")
    print("===================================\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    # Load dataset and reproduce exact split.
    dataset = WorldDataset(DATASET_DIR)

    train_indices, validation_indices = (
        create_dataset_split(dataset)
    )

    print("Training examples:", len(train_indices))
    print("Validation examples:", len(validation_indices))

    # Load trained model.
    model = WorldModel().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    print("\nTrained model loaded successfully!")

    action_names = {
        0: "W",
        1: "A",
        2: "S",
        3: "D",
        4: "E"
    }

    environment_errors = defaultdict(list)
    action_errors = defaultdict(list)

    all_errors = []

    # Save one visual example per environment/action.
    comparison_examples = {}

    # ======================================
    # EVALUATE ALL VALIDATION EXAMPLES
    # ======================================

    with torch.inference_mode():

        for index in validation_indices:

            record = dataset.records[index]
            sample = dataset[index]

            input_image = sample["input"].unsqueeze(0).to(DEVICE)
            action = sample["action"].unsqueeze(0).to(DEVICE)
            target = sample["target"].unsqueeze(0).to(DEVICE)

            prediction = model(input_image, action)

            mae = torch.mean(
                torch.abs(prediction - target)
            ).item()

            environment = record["environment"]
            action_name = action_names[
                sample["action"].item()
            ]

            all_errors.append(mae)
            environment_errors[environment].append(mae)
            action_errors[action_name].append(mae)

            # Keep the first validation example
            # for each environment/action pair.
            key = (environment, action_name)

            if key not in comparison_examples:

                comparison_examples[key] = {
                    "input": to_pil(
                        sample["input"].cpu()
                    ),
                    "actual": to_pil(
                        sample["target"].cpu()
                    ),
                    "predicted": to_pil(
                        prediction.squeeze(0).cpu()
                    ),
                    "mae": mae,
                    "episode": record["episode"]
                }

    # ======================================
    # PRINT ENVIRONMENT RESULTS
    # ======================================

    print("\nEnvironment-wise MAE:")

    for environment, errors in sorted(
        environment_errors.items()
    ):

        average = sum(errors) / len(errors)

        print(
            f"{environment}: "
            f"{average:.6f} "
            f"({len(errors)} examples)"
        )

    # ======================================
    # PRINT ACTION RESULTS
    # ======================================

    print("\nAction-wise MAE:")

    for action_name in ["W", "A", "S", "D", "E"]:

        errors = action_errors[action_name]

        if errors:
            average = sum(errors) / len(errors)

            print(
                f"{action_name}: "
                f"{average:.6f} "
                f"({len(errors)} examples)"
            )

    # ======================================
    # SAVE COMPARISON IMAGES
    # ======================================

    environments = sorted(environment_errors.keys())

    for environment in environments:

        examples = []

        for action_name in ["W", "A", "S", "D", "E"]:

            key = (environment, action_name)

            if key in comparison_examples:
                examples.append(
                    (action_name, comparison_examples[key])
                )

        if not examples:
            continue

        row_height = IMAGE_SIZE + LABEL_HEIGHT

        comparison = Image.new(
            "RGB",
            (
                IMAGE_SIZE * 3,
                row_height * len(examples)
            ),
            "black"
        )

        draw = ImageDraw.Draw(comparison)

        for row, (action_name, result) in enumerate(examples):

            y = row * row_height

            comparison.paste(
                result["input"],
                (0, y + LABEL_HEIGHT)
            )

            comparison.paste(
                result["actual"],
                (IMAGE_SIZE, y + LABEL_HEIGHT)
            )

            comparison.paste(
                result["predicted"],
                (IMAGE_SIZE * 2, y + LABEL_HEIGHT)
            )

            draw.text(
                (5, y + 5),
                (
                    f"Action: {action_name} | "
                    f"Episode: {result['episode']} | "
                    f"MAE: {result['mae']:.6f}"
                ),
                fill="white"
            )

        safe_name = os.path.splitext(environment)[0]

        output_path = os.path.join(
            OUTPUT_DIR,
            f"{safe_name}_validation_comparison.png"
        )

        comparison.save(output_path)

        print("\nComparison saved:", output_path)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    overall_mae = sum(all_errors) / len(all_errors)

    print("\n===================================")
    print(" VALIDATION TEST SUMMARY")
    print("===================================")

    print("Total validation examples:", len(all_errors))
    print("Environments tested:", len(environment_errors))
    print("Overall Validation MAE:", f"{overall_mae:.6f}")

    print("\nVALIDATION TEST COMPLETED")


if __name__ == "__main__":
    test_validation()
