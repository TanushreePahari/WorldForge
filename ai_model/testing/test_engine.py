
import os
import sys

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

sys.path.insert(0, BASE_DIR)

from backend.simulator.engine.world_engine import WorldEngine


IMAGE_PATH = os.path.join(
    BASE_DIR,
    "data",
    "environments",
    "bedroom.png"
)


def test_engine():

    engine = WorldEngine(IMAGE_PATH)

    print("\nWORLD ENGINE TEST")
    print("=================")

    print("Starting position:",
          engine.position_x, engine.position_y)

    # Test movement.
    engine.process_action("W")
    print("After W:",
          engine.position_x, engine.position_y)

    engine.process_action("A")
    print("After A:",
          engine.position_x, engine.position_y)

    engine.process_action("S")
    print("After S:",
          engine.position_x, engine.position_y)

    engine.process_action("D")
    print("After D:",
          engine.position_x, engine.position_y)

    # Test interaction.
    engine.process_action("E")
    print("Interaction active:",
          engine.interaction_active)

    # Test boundaries.
    for _ in range(100):
        engine.process_action("W")

    inside_bounds = (
        0 <= engine.position_x < engine.width
        and 0 <= engine.position_y < engine.height
    )

    print("Player inside environment:", inside_bounds)

    # Save test image.
    output_dir = os.path.join(BASE_DIR, "outputs")
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(
        output_dir,
        "engine_test.png"
    )

    engine.current_image.save(output_path)

    print("Test image saved:", output_path)
    print("\nENGINE TEST COMPLETED")


if __name__ == "__main__":
    test_engine()
