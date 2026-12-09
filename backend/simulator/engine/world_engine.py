
from PIL import Image, ImageDraw


class WorldEngine:
    """
    WorldForge interactive 2D simulation engine.

    The environment remains static while a player
    moves and interacts with objects.
    """

    def __init__(self, image_path):

        self.original_image = Image.open(
            image_path
        ).convert("RGB")

        self.width, self.height = self.original_image.size

        self.movement_step = 20

        self.player_radius = max(
            6,
            min(self.width, self.height) // 25
        )

        self.reset()

    def reset(self):

        # Place player at the center.
        self.position_x = self.width // 2
        self.position_y = self.height // 2

        self.action_count = 0
        self.interaction_active = False

        return self.generate_frame()

    def process_action(self, action):

        action = action.upper()

        if action not in ["W", "A", "S", "D", "E"]:
            raise ValueError(
                f"Invalid action: {action}"
            )

        if action == "W":
            self.position_y -= self.movement_step

        elif action == "S":
            self.position_y += self.movement_step

        elif action == "A":
            self.position_x -= self.movement_step

        elif action == "D":
            self.position_x += self.movement_step

        elif action == "E":
            self.interaction_active = (
                not self.interaction_active
            )

        # Keep player inside environment.
        self.position_x = max(
            self.player_radius,
            min(
                self.width - self.player_radius,
                self.position_x
            )
        )

        self.position_y = max(
            self.player_radius,
            min(
                self.height - self.player_radius,
                self.position_y
            )
        )

        self.action_count += 1

        return self.generate_frame()

    def generate_frame(self):

        # Keep the background unchanged.
        frame = self.original_image.copy()

        draw = ImageDraw.Draw(frame)

        x = self.position_x
        y = self.position_y
        r = self.player_radius

        # Draw player.
        player_color = (
            (255, 180, 0)
            if self.interaction_active
            else (0, 180, 255)
        )

        draw.ellipse(
            (x - r, y - r, x + r, y + r),
            fill=player_color,
            outline=(255, 255, 255),
            width=2
        )

        # Draw interaction indicator.
        if self.interaction_active:

            draw.ellipse(
                (
                    x - r - 5,
                    y - r - 5,
                    x + r + 5,
                    y + r + 5
                ),
                outline=(255, 220, 0),
                width=2
            )

        # Draw simulation information.
        draw.rectangle(
            (0, 0, min(self.width, 150), 30),
            fill=(10, 20, 35)
        )

        draw.text(
            (5, 5),
            f"Steps: {self.action_count}",
            fill=(255, 255, 255)
        )

        self.current_image = frame

        return frame
