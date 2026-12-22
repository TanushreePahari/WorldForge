# Phase 8: WorldForge Agent API

## Overview

The WorldForge Agent API allows external agents to upload an
environment and perform simulation actions through Django
HTTP endpoints.

## Implementation

- Django backend
- API key authentication
- Session-based simulation state
- PyTorch next-frame prediction
- Pillow image validation
- Automated Django tests

## Authentication

Both agent endpoints require the following HTTP header:

X-WorldForge-API-Key: YOUR_API_KEY

The server reads the configured key from the
WORLDFORGE_AGENT_API_KEY environment variable.

Never commit the actual API key to Git.

## Endpoint 1: Upload Environment

POST /api/agent/upload/

### Request

Content type: multipart/form-data

| Field | Type | Description |
|---|---|---|
| image | File | Environment image |

The image must pass Pillow validation and must not exceed
10 MB (10,485,760 bytes).

### Successful Response

HTTP 201 Created

The response includes:

- status
- project
- message
- image_url

Uploading an environment resets the session action history.

## Endpoint 2: Execute Action

POST /api/agent/step/

### Request

Content type: application/json

Example:

{
    "action": "W"
}

### Supported Actions

| Action | Operation |
|---|---|
| W | Move up |
| A | Move left |
| S | Move down |
| D | Move right |
| E | Toggle interaction indicator |

### Successful Response

HTTP 200 OK

The response includes:

- status
- action
- action_count
- frame_url
- predicted_frame_url
- prediction_error

If AI prediction fails, the simulation can still return
the actual frame and report the prediction error.

## Agent Workflow

1. Configure the API key on the server.
2. Upload an environment using the upload endpoint.
3. Preserve the session cookie returned by Django.
4. Send an action using the step endpoint.
5. Retrieve the actual and predicted frame URLs.
6. Repeat steps 4 and 5 using the same session.

## Error Responses

| HTTP status | Meaning |
|---|---|
| 400 | Invalid request, image or action |
| 401 | Invalid or missing API key |
| 405 | HTTP method not allowed |
| 500 | Simulation processing error |
| 503 | Server API key not configured |

## Automated Testing

Run the tests from the project root:

    .\backend\venv\Scripts\python.exe .\backend\manage.py test simulator

The current test suite contains 18 passing tests covering:

- Agent authentication
- HTTP method validation
- JSON and action validation
- Missing environment handling
- Simulation actions
- AI prediction failure handling
- Environment upload validation
- Upload size boundary checks

## Current Limitations

- Simulation state is reconstructed from session action history.
- AI prediction is performed one step at a time.
- Communication uses synchronous HTTP requests.
- Continuous WebSocket streaming is not implemented.
- Production deployment requires additional security,
  resource limits and deployment configuration.

## Status

The Agent API foundation is implemented and tested.
