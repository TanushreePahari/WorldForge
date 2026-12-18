
from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

from simulator import views as simulator_views


urlpatterns = [
    path('admin/', admin.site.urls),

    # WorldForge dashboard and simulation routes
    path('', include('simulator.urls')),

    # Existing simulation API routes
    path('api/', include('simulator.urls')),

    # Secure external Agent API
    path(
        'api/agent/upload/',
        simulator_views.agent_upload_environment,
        name='agent_upload'
    ),

    path(
        'api/agent/step/',
        simulator_views.agent_step,
        name='agent_step'
    ),
]


# Serve uploaded media files during development
if settings.DEBUG:
    urlpatterns += static(
        settings.MEDIA_URL,
        document_root=settings.MEDIA_ROOT
    )
