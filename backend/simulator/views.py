
import uuid
import json
import secrets
from io import BytesIO

from PIL import Image

from django.conf import settings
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
# API KEY AUTHENTICATION
# =====================================

def _authenticate_agent(request):

    configured_key = getattr(
        settings,
        "WORLDFORGE_AGENT_API_KEY",
        None
    )

    if not configured_key:
        return JsonResponse({
            "status": "error",
            "error": "Agent API key is not configured on the server."
        }, status=503)

    provided_key = request.headers.get(
        "X-WorldForge-API-Key",
        ""
    )

    if not secrets.compare_digest(
        str(provided_key),
        str(configured_key)
    ):
        return JsonResponse({
            "status": "error",
            "error": "Invalid or missing API key."
        }, status=401)

    return None


# =====================================
# SHARED ENVIRONMENT UPLOAD PROCESSOR
# =====================================

def _process_environment_upload(request):

    uploaded_file = request.FILES.get("image")

    if not uploaded_file:
        return JsonResponse({
            "status": "error",
            "error": "Please upload an image."
        }, status=400)

    if uploaded_file.size > 10 * 1024 * 1024:
        return JsonResponse({
            "status": "error",
            "error": "Image size must be less than 10 MB."
        }, status=400)

    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)

    except Exception:
        return JsonResponse({
            "status": "error",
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
# DASHBOARD ENVIRONMENT IMAGE UPLOAD
# =====================================

@csrf_exempt
def upload_environment(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    return _process_environment_upload(request)


# =====================================
# EXTERNAL AGENT ENVIRONMENT UPLOAD
# =====================================

@csrf_exempt
def agent_upload_environment(request):

    if request.method != "POST":
        return JsonResponse({
            "status": "error",
            "error": "Only POST requests are allowed."
        }, status=405)

    # Authenticate before processing the uploaded file.

    authentication_error = _authenticate_agent(request)

    if authentication_error:
        return authentication_error

    return _process_environment_upload(request)


# =====================================
# SHARED SIMULATION ACTION PROCESSOR
# =====================================

def _execute_simulation_action(request, action):

    image_path = request.session.get(
        "worldforge_environment"
    )

    if not image_path:
        return JsonResponse({
            "status": "error",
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

        # Capture current frame before the new action.

        current_frame = engine.generate_frame()

        # Generate AI prediction.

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

        # Generate actual simulation frame.

        actual_frame = engine.process_action(action)

        actions = previous_actions + [action]

        request.session["worldforge_actions"] = actions

        # Save actual frame.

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

        # Save AI-predicted frame separately.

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
            "status": "error",
            "error": str(error)
        }, status=500)


# =====================================
# DASHBOARD SIMULATION ACTION API
# =====================================

@csrf_exempt
def process_action(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    action = request.POST.get(
        "action", ""
    ).upper()

    if action not in ["W", "A", "S", "D", "E"]:
        return JsonResponse({
            "error": "Invalid action. Use W, A, S, D or E."
        }, status=400)

    return _execute_simulation_action(
        request,
        action
    )


# =====================================
# EXTERNAL AGENT STEP API
# =====================================

@csrf_exempt
def agent_step(request):

    if request.method != "POST":
        return JsonResponse({
            "status": "error",
            "error": "Only POST requests are allowed."
        }, status=405)

    # Authenticate external agent.

    authentication_error = _authenticate_agent(request)

    if authentication_error:
        return authentication_error

    # Read JSON request body.

    try:
        data = json.loads(request.body)

    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse({
            "status": "error",
            "error": "Invalid JSON request body."
        }, status=400)

    if not isinstance(data, dict):
        return JsonResponse({
            "status": "error",
            "error": "Request body must be a JSON object."
        }, status=400)

    # Validate requested action.

    action = data.get("action", "")

    if not isinstance(action, str):
        return JsonResponse({
            "status": "error",
            "error": "Action must be a string."
        }, status=400)

    action = action.upper()

    if action not in ["W", "A", "S", "D", "E"]:
        return JsonResponse({
            "status": "error",
            "error": "Invalid action. Use W, A, S, D or E."
        }, status=400)

    return _execute_simulation_action(
        request,
        action
    )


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

