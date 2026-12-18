
import uuid
from io import BytesIO

from PIL import Image

from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from .engine.world_engine import WorldEngine
from .ai.inference import worldforge_ai


# =====================================
# WORLDFORGE HOME PAGE
# =====================================

def home(request):
    return render(request, "simulator/home.html")


# =====================================
# IMAGE FILE HELPER
# =====================================

def _image_to_file(image):

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return ContentFile(buffer.getvalue())


# =====================================
# ENVIRONMENT IMAGE UPLOAD API
# =====================================

@csrf_exempt
def upload_environment(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    uploaded_file = request.FILES.get("image")

    if not uploaded_file:
        return JsonResponse({
            "error": "Please upload an image."
        }, status=400)

    if uploaded_file.size > 10 * 1024 * 1024:
        return JsonResponse({
            "error": "Image size must be less than 10 MB."
        }, status=400)

    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)

    except Exception:
        return JsonResponse({
            "error": "Invalid image file."
        }, status=400)

    file_path = default_storage.save(
        f"environments/{uploaded_file.name}",
        uploaded_file
    )

    request.session["worldforge_environment"] = file_path
    request.session["worldforge_actions"] = []

    image_url = request.build_absolute_uri(
        default_storage.url(file_path)
    )

    return JsonResponse({
        "project": "WorldForge",
        "message": "Environment image uploaded successfully!",
        "status": "success",
        "image_url": image_url
    }, status=201)


# =====================================
# PROCESS SIMULATION ACTION API
# =====================================

@csrf_exempt
def process_action(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    action = request.POST.get("action", "").upper()

    if action not in ["W", "A", "S", "D", "E"]:
        return JsonResponse({
            "error": "Invalid action. Use W, A, S, D or E."
        }, status=400)

    image_path = request.session.get(
        "worldforge_environment"
    )

    if not image_path:
        return JsonResponse({
            "error": "Please upload an environment image first."
        }, status=400)

    try:

        # Reconstruct the current simulation state.

        engine = WorldEngine(
            default_storage.path(image_path)
        )

        previous_actions = request.session.get(
            "worldforge_actions", []
        )

        for previous_action in previous_actions:
            engine.process_action(previous_action)

        # Capture the current frame before the new action.

        current_frame = engine.generate_frame()

        # Generate AI prediction independently.

        predicted_frame = None
        prediction_error = None

        try:

            predicted_frame = (
                worldforge_ai.predict_next_frame(
                    current_frame,
                    action
                )
            )

        except Exception as error:

            prediction_error = str(error)

        # Generate the actual WorldEngine frame.

        actual_frame = engine.process_action(action)

        actions = previous_actions + [action]

        request.session["worldforge_actions"] = actions

        # Save actual simulation frame.

        actual_filename = (
            f"generated/{uuid.uuid4().hex}.png"
        )

        actual_saved_path = default_storage.save(
            actual_filename,
            _image_to_file(actual_frame)
        )

        actual_frame_url = request.build_absolute_uri(
            default_storage.url(actual_saved_path)
        )

        # Save AI prediction separately.

        predicted_frame_url = None

        if predicted_frame is not None:

            predicted_filename = (
                f"generated/predicted_{uuid.uuid4().hex}.png"
            )

            predicted_saved_path = default_storage.save(
                predicted_filename,
                _image_to_file(predicted_frame)
            )

            predicted_frame_url = request.build_absolute_uri(
                default_storage.url(predicted_saved_path)
            )

        return JsonResponse({
            "status": "success",
            "action": action,
            "action_count": engine.action_count,
            "frame_url": actual_frame_url,
            "predicted_frame_url": predicted_frame_url,
            "prediction_error": prediction_error
        })

    except Exception as error:

        return JsonResponse({
            "error": str(error)
        }, status=500)


# =====================================
# RESET SIMULATION API
# =====================================

@csrf_exempt
def reset_simulation(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    image_path = request.session.get(
        "worldforge_environment"
    )

    if not image_path:
        return JsonResponse({
            "error": "Please upload an environment image first."
        }, status=400)

    try:

        engine = WorldEngine(
            default_storage.path(image_path)
        )

        frame = engine.reset()

        request.session["worldforge_actions"] = []

        filename = f"generated/{uuid.uuid4().hex}.png"

        saved_path = default_storage.save(
            filename,
            _image_to_file(frame)
        )

        frame_url = request.build_absolute_uri(
            default_storage.url(saved_path)
        )

        return JsonResponse({
            "status": "success",
            "message": "Simulation reset successfully.",
            "action_count": 0,
            "frame_url": frame_url
        })

    except Exception as error:

        return JsonResponse({
            "error": str(error)
        }, status=500)
