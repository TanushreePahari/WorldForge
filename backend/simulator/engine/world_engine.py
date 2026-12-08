
from PIL import Image, ImageDraw


class WorldEngine:
    """
    Basic WorldForge simulation engine.

    This prototype processes keyboard actions and creates
    simple visual changes to the environment image.
    """

    def __init__(self, image_path):
        self.original_image = Image.open(image_path).convert("RGB")
        self.current_image = self.original_image.copy()

        self.width, self.height = self.original_image.size

        self.position_x = 0
        self.position_y = 0

        self.movement_step = 20
        self.action_count = 0

    def process_action(self, action):

        action = action.upper()

        if action not in ["W", "A", "S", "D", "E"]:
            raise ValueError("Invalid action")

        if action == "W":
            self.position_y += self.movement_step

        elif action == "S":
            self.position_y -= self.movement_step

        elif action == "A":
            self.position_x += self.movement_step

        elif action == "D":
            self.position_x -= self.movement_step

        elif action == "E":
            pass

        self.action_count += 1

        return self.generate_frame(action)

    def generate_frame(self, action):

        frame = self.original_image.transform(
            (self.width, self.height),
            Image.Transform.AFFINE,
            (
                1, 0, self.position_x,
                0, 1, self.position_y
            ),
            resample=Image.Resampling.BICUBIC,
            fillcolor=(25, 30, 45)
        )

        draw = ImageDraw.Draw(frame)

        draw.rectangle(
            (10, 10, 230, 65),
            fill=(10, 20, 35)
        )

        draw.text(
            (20, 20),
            f"Action: {action}",
            fill=(0, 220, 255)
        )

        draw.text(
            (20, 42),
            f"Steps: {self.action_count}",
            fill=(255, 255, 255)
        )

        self.current_image = frame

        return frame

    def reset(self):

        self.position_x = 0
        self.position_y = 0
        self.action_count = 0

        self.current_image = self.original_image.copy()

        return self.current_image
