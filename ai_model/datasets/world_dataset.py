
import os
import json

import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms


# ==========================================
# WORLDFORGE DATASET LOADER
# ==========================================

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4,
}


class WorldDataset(Dataset):

    def __init__(self, dataset_dir):

        self.dataset_dir = dataset_dir

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor()
        ])

        metadata_path = os.path.join(
            dataset_dir,
            "metadata.json"
        )

        if not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"Metadata not found: {metadata_path}"
            )

        with open(metadata_path, "r", encoding="utf-8") as file:
            self.records = json.load(file)

        if not self.records:
            raise ValueError("Dataset contains no examples.")

        print(
            f"Loaded {len(self.records)} WorldForge examples."
        )

    def __len__(self):

        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        input_path = os.path.join(
            self.dataset_dir,
            record["input"]
        )

        target_path = os.path.join(
            self.dataset_dir,
            record["target"]
        )

        # Load images and convert to RGB.
        input_image = Image.open(input_path).convert("RGB")
        target_image = Image.open(target_path).convert("RGB")

        # Convert images into PyTorch tensors.
        input_tensor = self.transform(input_image)
        target_tensor = self.transform(target_image)

        # Convert action into numerical index.
        action = record["action"].upper()

        if action not in ACTION_TO_INDEX:
            raise ValueError(
                f"Unknown action: {action}"
            )

        action_tensor = torch.tensor(
            ACTION_TO_INDEX[action],
            dtype=torch.long
        )

        return {
            "input": input_tensor,
            "action": action_tensor,
            "target": target_tensor
        }
