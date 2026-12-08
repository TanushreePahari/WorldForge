
import uuid

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage

from PIL import Image

from .engine.world_engine import WorldEngine


# =====================================
# WORLDFORGE HOME PAGE
# =====================================

def home(request):
    return render(request, "simulator/home.html")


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

    image_path = request.session.get("worldforge_environment")

    if not image_path:
        return JsonResponse({
            "error": "Please upload an environment image first."
        }, status=400)

    try:
        engine = WorldEngine(
            default_storage.path(image_path)
        )

        previous_actions = request.session.get(
            "worldforge_actions", []
        )

        for previous_action in previous_actions:
            engine.process_action(previous_action)

        frame = engine.process_action(action)

        actions = previous_actions + [action]
        request.session["worldforge_actions"] = actions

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
            "action": action,
            "action_count": engine.action_count,
            "frame_url": frame_url
        })

    except Exception as error:
        return JsonResponse({
            "error": str(error)
        }, status=500)


# =====================================
# IMAGE FILE HELPER
# =====================================

from io import BytesIO
from django.core.files.base import ContentFile


def _image_to_file(image):

    buffer = BytesIO()
    image.save(buffer, format="PNG")

    return ContentFile(buffer.getvalue())


# =====================================
# RESET SIMULATION API
# =====================================

@csrf_exempt
def reset_simulation(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    image_path = request.session.get("worldforge_environment")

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

