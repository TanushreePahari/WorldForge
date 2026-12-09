
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# WORLDFORGE U-NET WORLD MODEL
# ==========================================

IMAGE_SIZE = 128

ACTION_TO_INDEX = {
    "W": 0,
    "A": 1,
    "S": 2,
    "D": 3,
    "E": 4,
}


class WorldModel(nn.Module):

    def __init__(self):

        super().__init__()

        # ==================================
        # ENCODER
        # ==================================

        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(inplace=True)
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(inplace=True)
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(inplace=True)
        )

        self.enc4 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(inplace=True)
        )

        # ==================================
        # ACTION ENCODER
        # ==================================

        self.action_encoder = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(inplace=True)
        )

        # ==================================
        # DECODER
        # ==================================

        self.up1 = nn.ConvTranspose2d(
            320, 128, 4, 2, 1
        )

        self.dec1 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.ConvTranspose2d(
            128, 64, 4, 2, 1
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.ConvTranspose2d(
            64, 32, 4, 2, 1
        )

        self.dec3 = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True)
        )

        self.up4 = nn.ConvTranspose2d(
            32, 16, 4, 2, 1
        )

        self.output_layer = nn.Sequential(
            nn.Conv2d(16, 3, 3, padding=1),
            nn.Sigmoid()
        )

    # ======================================
    # FORWARD PASS
    # ======================================

    def forward(self, image, action):

        # Encoder features.
        e1 = self.enc1(image)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        # Encode action.
        action_one_hot = F.one_hot(
            action.long(),
            num_classes=5
        ).float()

        action_features = self.action_encoder(
            action_one_hot
        )

        # Expand action features.
        action_features = action_features.unsqueeze(
            -1
        ).unsqueeze(-1)

        action_features = action_features.expand(
            -1, -1,
            e4.shape[2],
            e4.shape[3]
        )

        # Combine image and action features.
        combined = torch.cat(
            [e4, action_features],
            dim=1
        )

        # Decoder with skip connections.
        d1 = self.up1(combined)

        d1 = torch.cat(
            [d1, e3],
            dim=1
        )

        d1 = self.dec1(d1)

        d2 = self.up2(d1)

        d2 = torch.cat(
            [d2, e2],
            dim=1
        )

        d2 = self.dec2(d2)

        d3 = self.up3(d2)

        d3 = torch.cat(
            [d3, e1],
            dim=1
        )

        d3 = self.dec3(d3)

        d4 = self.up4(d3)

        predicted_frame = self.output_layer(d4)

        return predicted_frame
