"""Demo client for the WorldForge Agent API."""

import argparse
import http.cookiejar
import json
import mimetypes
import os
import secrets
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPCookieProcessor,
    Request,
    build_opener,
)


def send_request(opener, url, api_key, body, content_type):
    """Send a POST request using the shared session."""
    request = Request(
        url,
        data=body,
        headers={
            "X-WorldForge-API-Key": api_key,
            "Content-Type": content_type,
        },
        method="POST",
    )

    with opener.open(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def upload_environment(opener, base_url, api_key, image_path):
    """Upload an environment image as multipart form data."""
    boundary = "WorldForge" + secrets.token_hex(16)
    mime_type = (
        mimetypes.guess_type(image_path.name)[0]
        or "application/octet-stream"
    )

    # Use a fixed filename to keep the multipart header simple.
    filename = "environment" + image_path.suffix.lower()

    header = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; '
        f'filename="{filename}"\r\n'
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8")

    footer = f"\r\n--{boundary}--\r\n".encode("utf-8")
    body = header + image_path.read_bytes() + footer

    return send_request(
        opener,
        f"{base_url}/api/agent/upload/",
        api_key,
        body,
        f"multipart/form-data; boundary={boundary}",
    )


def execute_action(opener, base_url, api_key, action):
    """Send one simulation action."""
    body = json.dumps({"action": action}).encode("utf-8")

    return send_request(
        opener,
        f"{base_url}/api/agent/step/",
        api_key,
        body,
        "application/json",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Upload an environment and run WorldForge actions."
    )
    parser.add_argument(
        "--image",
        required=True,
        type=Path,
        help="Path to the environment image.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="Django server URL.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("WORLDFORGE_AGENT_API_KEY")
    if not api_key:
        print("Error: Set WORLDFORGE_AGENT_API_KEY first.")
        return 1

    if not args.image.is_file():
        print(f"Error: Image not found: {args.image}")
        return 1

    base_url = args.base_url.rstrip("/")

    # Reuse this cookie jar for upload and all subsequent actions.
    cookie_jar = http.cookiejar.CookieJar()
    opener = build_opener(HTTPCookieProcessor(cookie_jar))

    try:
        print("Uploading environment...")
        upload = upload_environment(
            opener, base_url, api_key, args.image
        )
        print("Upload response:", upload)

        for action in ["W", "A", "S", "D", "E"]:
            result = execute_action(
                opener, base_url, api_key, action
            )

            print(f"\nAction: {action}")
            print("Action count:", result.get("action_count"))
            print("Actual frame:", result.get("frame_url"))
            print("Predicted frame:", result.get("predicted_frame_url"))

            if result.get("prediction_error"):
                print("Prediction error:", result["prediction_error"])

        print("\nAgent demo completed.")
        return 0

    except HTTPError as error:
        print(f"HTTP error {error.code}: {error.reason}")
        print(error.read().decode("utf-8", errors="replace"))
    except URLError as error:
        print(f"Connection failed: {error.reason}")
        print("Check that the Django server is running.")
    except (OSError, ValueError) as error:
        print(f"Demo failed: {error}")

    return 1


if __name__ == "__main__":
    sys.exit(main())