
from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"),

    # Image upload
    path("upload/", views.upload_environment, name="upload_environment"),

    # Simulation actions
    path("action/", views.process_action, name="process_action"),

    # Reset simulation
    path("reset/", views.reset_simulation, name="reset_simulation"),
]
