
import sys
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageChops, ImageStat


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.simulator.engine.world_engine import WorldEngine
from backend.simulator.ai.inference import worldforge_ai


ENVIRONMENT_DIR = BASE_DIR / "data" / "environments"

OUTPUT_DIR = (
    BASE_DIR
    / "outputs"
    / "dashboard_integration"
)

CSV_PATH = OUTPUT_DIR / "dashboard_integration_results.csv"

COMPARISON_DIR = OUTPUT_DIR / "comparisons"


# ==========================================
# TEST CONFIGURATION
# ==========================================

ACTIONS = ["W", "A", "S", "D", "E"]

SUPPORTED_FORMATS = [
    ".png",
    ".jpg",
    ".jpeg"
]

PREVIEW_WIDTH = 512
PREVIEW_HEIGHT = 288


# ==========================================
# MAE CALCULATION
# ==========================================

def calculate_mae(actual_image, predicted_image):

    actual_image = actual_image.convert("RGB")
    predicted_image = predicted_image.convert("RGB")

    if actual_image.size != predicted_image.size:
        predicted_image = predicted_image.resize(
            actual_image.size,
            Image.Resampling.BILINEAR
        )

    difference = ImageChops.difference(
        actual_image,
        predicted_image
    )

    channel_means = ImageStat.Stat(
        difference
    ).mean

    mae = sum(channel_means) / len(channel_means)

    return mae / 255.0


# ==========================================
# SAVE VISUAL COMPARISON
# ==========================================

def save_comparison(
    environment_name,
    action,
    current_frame,
    actual_frame,
    predicted_frame
):

    images = [
        ("CURRENT FRAME", current_frame),
        ("ACTUAL NEXT FRAME", actual_frame),
        ("AI PREDICTION", predicted_frame)
    ]

    canvas_width = PREVIEW_WIDTH * 3
    canvas_height = PREVIEW_HEIGHT + 55

    canvas = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        (15, 20, 30)
    )

    draw = ImageDraw.Draw(canvas)

    for index, (label, image) in enumerate(images):

        preview = image.convert("RGB").resize(
            (PREVIEW_WIDTH, PREVIEW_HEIGHT),
            Image.Resampling.LANCZOS
        )

        x_position = index * PREVIEW_WIDTH

        canvas.paste(
            preview,
            (x_position, 55)
        )

        draw.text(
            (x_position + 10, 18),
            label,
            fill=(255, 255, 255)
        )

    filename = (
        f"{Path(environment_name).stem}"
        f"_{action}.png"
    )

    canvas.save(
        COMPARISON_DIR / filename
    )


# ==========================================
# MAIN TEST
# ==========================================

def main():

    print("\n========================================")
    print(" WORLDFORGE DASHBOARD AI QUALITY TEST")
    print("========================================\n")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    COMPARISON_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    environment_files = sorted(
        path
        for path in ENVIRONMENT_DIR.iterdir()
        if path.suffix.lower() in SUPPORTED_FORMATS
    )

    if not environment_files:
        raise FileNotFoundError(
            f"No environment images found in {ENVIRONMENT_DIR}"
        )

    print("Loading scheduled sampling AI model...")

    worldforge_ai.load_model()

    print("AI model loaded successfully!\n")

    results = []

    # ======================================
    # ENVIRONMENT LOOP
    # ======================================

    for environment_path in environment_files:

        environment_name = environment_path.name

        print("----------------------------------------")
        print("Environment:", environment_name)
        print("----------------------------------------")

        # ==================================
        # ACTION LOOP
        # ==================================

        for action in ACTIONS:

            try:

                engine = WorldEngine(
                    str(environment_path)
                )

                current_frame = engine.generate_frame()

                # Generate AI prediction before action.

                predicted_frame = (
                    worldforge_ai.predict_next_frame(
                        current_frame,
                        action
                    )
                )

                # Generate actual next frame.

                actual_frame = engine.process_action(
                    action
                )

                # Calculate MAE.

                mae = calculate_mae(
                    actual_frame,
                    predicted_frame
                )

                # Save visual comparison.

                save_comparison(
                    environment_name,
                    action,
                    current_frame,
                    actual_frame,
                    predicted_frame
                )

                results.append({
                    "environment": environment_name,
                    "action": action,
                    "mae": mae,
                    "status": "success"
                })

                print(
                    f"Action: {action} | "
                    f"MAE: {mae:.6f} | SUCCESS"
                )

            except Exception as error:

                results.append({
                    "environment": environment_name,
                    "action": action,
                    "mae": "",
                    "status": f"failed: {error}"
                })

                print(
                    f"Action: {action} | FAILED: {error}"
                )

    # ======================================
    # SAVE CSV REPORT
    # ======================================

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "environment",
                "action",
                "mae",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # ======================================
    # FINAL SUMMARY
    # ======================================

    successful_results = [
        result
        for result in results
        if result["status"] == "success"
    ]

    failed_results = [
        result
        for result in results
        if result["status"] != "success"
    ]

    print("\n========================================")
    print(" WORLDFORGE TEST SUMMARY")
    print("========================================")

    print("Environments:", len(environment_files))
    print("Actions per environment:", len(ACTIONS))
    print("Total tests:", len(results))
    print("Successful tests:", len(successful_results))
    print("Failed tests:", len(failed_results))

    if successful_results:

        average_mae = sum(
            result["mae"]
            for result in successful_results
        ) / len(successful_results)

        print(
            f"\nOverall Average MAE: {average_mae:.6f}"
        )

        print("\nEnvironment-wise MAE:")

        for environment_path in environment_files:

            environment_name = environment_path.name

            environment_results = [
                result
                for result in successful_results
                if result["environment"] == environment_name
            ]

            if environment_results:

                environment_mae = sum(
                    result["mae"]
                    for result in environment_results
                ) / len(environment_results)

                print(
                    f"{environment_name}: "
                    f"{environment_mae:.6f}"
                )

    print("\nCSV report saved:")
    print(CSV_PATH)

    print("\nVisual comparisons saved:")
    print(COMPARISON_DIR)

    print("\n========================================")
    print(" TEST COMPLETED")
    print("========================================")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
