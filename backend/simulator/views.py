
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.conf import settings
from PIL import Image
from io import BytesIO


def home(request):
    return JsonResponse({
        "project": "WorldForge",
        "message": "WorldForge Backend is running successfully!",
        "status": "online",
        "version": "1.0.0"
    })


@csrf_exempt
def upload_environment(request):

    if request.method != "POST":
        return JsonResponse({
            "error": "Only POST requests are allowed."
        }, status=405)

    uploaded_file = request.FILES.get("image")

    if not uploaded_file:
        return JsonResponse({
            "error": "Please upload an image using the 'image' field."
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

    image_url = request.build_absolute_uri(
        default_storage.url(file_path)
    )

    return JsonResponse({
        "project": "WorldForge",
        "message": "Environment image uploaded successfully!",
        "status": "success",
        "image_url": image_url
    }, status=201)
