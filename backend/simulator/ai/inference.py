
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[3]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from ai_model.networks.world_model import (
    WorldModel,
    ACTION_TO_INDEX
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

DEVICE = torch.device("cpu")

IMAGE_SIZE = 128

CHECKPOINT_PATH = (
    BASE_DIR
    / "checkpoints"
    / "worldforge_model_scheduled_sampling.pth"
)

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ==========================================
# AI INFERENCE SERVICE
# ==========================================

class WorldForgeInference:

    def __init__(self):
        self.model = None

    def load_model(self):

        if self.model is not None:
            return

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {CHECKPOINT_PATH}"
            )

        model = WorldModel().to(DEVICE)

        state_dict = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state_dict)
        model.eval()

        self.model = model

    def predict_next_frame(self, current_frame, action):

        action = action.upper()

        if action not in ACTION_TO_INDEX:
            raise ValueError(
                f"Invalid action: {action}"
            )

        self.load_model()

        current_frame = current_frame.convert("RGB")
        original_size = current_frame.size

        input_tensor = IMAGE_TRANSFORM(
            current_frame
        ).unsqueeze(0).to(DEVICE)

        action_tensor = torch.tensor(
            [ACTION_TO_INDEX[action]],
            dtype=torch.long,
            device=DEVICE
        )

        with torch.inference_mode():

            predicted_tensor = self.model(
                input_tensor,
                action_tensor
            )

        predicted_image = transforms.ToPILImage()(
            predicted_tensor.squeeze(0).cpu()
        )

        predicted_image = predicted_image.resize(
            original_size,
            Image.Resampling.BILINEAR
        )

        return predicted_image


# ==========================================
# SHARED INFERENCE INSTANCE
# ==========================================

worldforge_ai = WorldForgeInference()
