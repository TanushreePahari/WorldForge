
import os
import sys
from collections import defaultdict

import torch
from PIL import Image, ImageDraw
from torchvision import transforms

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

sys.path.insert(0, BASE_DIR)

from ai_model.networks.world_model import WorldModel
from ai_model.datasets.world_dataset import WorldDataset
from ai_model.training.train import create_dataset_split, DATASET_DIR


MODEL_PATH = os.path.join(
    BASE_DIR, "checkpoints", "worldforge_model.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "validation"
)

IMAGE_SIZE = 128
DEVICE = torch.device("cpu")

ACTIONS = {
    0: "W",
    1: "A",
    2: "S",
    3: "D",
    4: "E",
}

to_pil = transforms.ToPILImage()


def test_validation():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("\n===================================")
    print(" WORLDFORGE VALIDATION TEST")
    print("===================================\n")

    dataset = WorldDataset(DATASET_DIR)

    _, validation_indices = create_dataset_split(dataset)

    print("Validation examples:", len(validation_indices))

    model = WorldModel().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    environment_errors = defaultdict(list)
    action_errors = defaultdict(list)
    saved_comparisons = set()

    total_error = 0.0
    total_samples = 0

    metadata = dataset.records

    with torch.inference_mode():

        for index in validation_indices:

            sample = dataset[index]

            input_image = sample["input"].unsqueeze(0).to(DEVICE)
            action = sample["action"].unsqueeze(0).to(DEVICE)
            target = sample["target"].to(DEVICE)

            prediction = model(input_image, action).squeeze(0)

            mae = torch.mean(
                torch.abs(prediction - target)
            ).item()

            record = metadata[index]

            environment = record["environment"]
            action_name = ACTIONS[int(sample["action"])]

            environment_errors[environment].append(mae)
            action_errors[action_name].append(mae)

            total_error += mae
            total_samples += 1

            key = (environment, action_name)

            if key not in saved_comparisons:

                input_pil = to_pil(input_image.squeeze(0).cpu())
                actual_pil = to_pil(target.cpu())
                predicted_pil = to_pil(prediction.cpu())

                comparison = Image.new(
                    "RGB",
                    (IMAGE_SIZE * 3, IMAGE_SIZE + 35),
                    "white"
                )

                comparison.paste(input_pil, (0, 35))
                comparison.paste(actual_pil, (IMAGE_SIZE, 35))
                comparison.paste(predicted_pil, (IMAGE_SIZE * 2, 35))

                draw = ImageDraw.Draw(comparison)

                draw.text((10, 10), "INPUT", fill="black")
                draw.text((IMAGE_SIZE + 10, 10), "ACTUAL", fill="black")
                draw.text((IMAGE_SIZE * 2 + 10, 10), "PREDICTED", fill="black")

                filename = (
                    f"{environment.replace('.png', '')}_{action_name}.png"
                )

                comparison.save(
                    os.path.join(OUTPUT_DIR, filename)
                )

                saved_comparisons.add(key)

    print("\n-----------------------------------")
    print("ENVIRONMENT-WISE VALIDATION MAE")
    print("-----------------------------------")

    for environment, errors in sorted(environment_errors.items()):

        print(
            f"{environment}: "
            f"{sum(errors) / len(errors):.6f}"
        )

    print("\n-----------------------------------")
    print("ACTION-WISE VALIDATION MAE")
    print("-----------------------------------")

    for action, errors in sorted(action_errors.items()):

        print(
            f"Action {action}: "
            f"{sum(errors) / len(errors):.6f}"
        )

    overall_mae = total_error / total_samples

    print("\n-----------------------------------")
    print("FINAL VALIDATION RESULT")
    print("-----------------------------------")

    print("Total validation samples:", total_samples)
    print(f"Overall Validation MAE: {overall_mae:.6f}")

    print("\nComparison images saved in:")
    print(OUTPUT_DIR)

    print("\nValidation test completed successfully!")


if __name__ == "__main__":
    test_validation()
