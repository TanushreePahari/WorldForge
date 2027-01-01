# WorldForge: Action-Conditioned Generative World Model Simulator

WorldForge is an AI-powered 2D world simulation project that uses an action-conditioned deep learning model to predict how an environment may change after an action.

The project combines a Django-based simulation dashboard, a PyTorch world model, generated training data, scheduled sampling, and an authenticated HTTP API that allows external agents to interact with the simulator.

## 1. Project Features

- **2D Environment Simulation:** Simulate movement across different environments.
- **Action-Conditioned Prediction:** Predict the next environment frame based on the current frame and an action.
- **PyTorch World Model:** Train and evaluate a deep learning model for next-frame prediction.
- **Scheduled Sampling:** Improve autoregressive prediction performance during training.
- **Django Dashboard:** Interact with the simulator through a web interface.
- **AI Prediction Display:** Compare actual simulation frames with AI-predicted frames.
- **Authenticated Agent API:** Upload environment images and execute simulation actions through authenticated HTTP endpoints.
- **Python Agent Demo:** Example client demonstrating API interaction.
- **Automated Tests:** Django tests covering simulator and API behavior.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Main programming language |
| Django 5.2 | Backend and dashboard |
| Django REST Framework | API framework dependency |
| PyTorch | Deep learning |
| TorchVision | Image transformations |
| NumPy | Numerical operations |
| Pillow | Image processing and validation |
| HTML, CSS, JavaScript | Dashboard interface |
| SQLite | Development database |

## 3. Project Architecture

```text
WorldForge/
|
|-- ai_model/
|   |-- datasets/
|   |-- networks/
|   |-- training/
|   |-- testing/
|
|-- backend/
|   |-- simulator/
|   |   |-- ai/
|   |   |-- engine/
|   |   |-- static/
|   |   |-- templates/
|   |   |-- tests.py
|   |   |-- views.py
|   |
|   |-- worldforge/
|   |-- manage.py
|
|-- checkpoints/
|   |-- worldforge_model_scheduled_sampling.pth
|
|-- data/
|   |-- environments/
|
|-- docs/
|   |-- FINAL_VERIFICATION.md
|   |-- PHASE_6_AUTOREGRESSIVE_OPTIMIZATION.md
|   |-- PHASE_7_REAL_TIME_INTEGRATION.md
|   |-- PHASE_8_AGENT_API.md
|   |-- PHASE_9_SUBMISSION_READINESS_AUDIT.md
|
|-- examples/
|   |-- agent_client_demo.py
|
|-- requirements.txt
|-- README.md
```

## 4. Simulation Environments

The project currently includes six environments:

- Bedroom
- Kitchen
- Landscape
- Living Room
- Office
- Warehouse

The simulation supports five actions:

| Action | Behavior |
|---|---|
| W | Move up |
| A | Move left |
| S | Move down |
| D | Move right |
| E | Toggle interaction indicator |

The E action currently toggles a visual interaction indicator. It does not implement full object interaction or physics.

## 5. Dataset

The initial generated dataset contains:

- 6 environments
- 20 episodes per environment
- 10 actions per episode
- 1,200 total examples
- 128-by-128 image tensors

Action encoding:

| Action | Encoding |
|---|---:|
| W | 0 |
| A | 1 |
| S | 2 |
| D | 3 |
| E | 4 |

The dataset is organized by environment and episode to support episode-wise training and validation.

## 6. AI Model and Training

WorldForge uses an action-conditioned PyTorch world model to predict the next environment frame.

The project includes:

- Baseline model training
- Episode-wise training and validation split
- Scheduled sampling
- Autoregressive prediction
- Long-horizon prediction evaluation
- Environment-wise and action-wise evaluation

### Baseline Model

The baseline model was trained using a 20% episode-wise validation split.

Reported baseline validation MAE:

**0.020276**

### Scheduled Sampling Model

Scheduled sampling was introduced to improve prediction when the model uses its own previous predictions as inputs during autoregressive rollouts.

The long-horizon evaluation reported:

- Scheduled-sampling MAE: approximately 0.074078
- Reported improvement over the baseline comparison: approximately 30.66%

These metrics come from different evaluation procedures and should not be interpreted as directly interchangeable validation metrics. The reported improvement refers to the long-horizon comparison used in the project's evaluation.

The scheduled-sampling checkpoint is:

```text
checkpoints/worldforge_model_scheduled_sampling.pth
```

## 7. Installation and Setup

The following instructions describe local development setup on Windows using PowerShell and Python 3.11.

### Step 1: Clone the repository

```powershell
git clone https://github.com/TanushreePahari/WorldForge.git
cd WorldForge
```

### Step 2: Create a Python virtual environment

```powershell
py -3.11 -m venv backend\venv
```

### Step 3: Install dependencies

```powershell
.\backend\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 4: Configure environment variables

Generate a Django secret key and an Agent API key:

```powershell
$secret = .\backend\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(50))"

$agentKey = .\backend\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

Create the local environment file:

```powershell
@"
SECRET_KEY=$secret
WORLDFORGE_AGENT_API_KEY=$agentKey
"@ | Set-Content -Encoding ascii .\backend\.env
```

Remove the temporary PowerShell variables:

```powershell
Remove-Variable secret
Remove-Variable agentKey
```

The `backend/.env` file contains local secrets and must never be committed to Git.

The `.gitignore` file excludes environment files from version control.

### Step 5: Apply database migrations

```powershell
.\backend\venv\Scripts\python.exe .\backend\manage.py migrate
```

### Step 6: Check the Django configuration

```powershell
.\backend\venv\Scripts\python.exe .\backend\manage.py check
```

A successful check should report:

```text
System check identified no issues (0 silenced).
```

### Step 7: Start the Django development server

```powershell
.\backend\venv\Scripts\python.exe .\backend\manage.py runserver
```

Open the dashboard:

http://127.0.0.1:8000/

The Django development server should remain running while using the dashboard or Agent API.

## 8. Dashboard Usage

1. Start the Django development server.
2. Open the dashboard in a browser.
3. Upload an environment image.
4. Execute simulation actions using the available controls.
5. Observe the actual simulation frame.
6. Observe the AI-predicted frame.
7. Compare the actual and predicted results.

The dashboard uses the PyTorch inference integration to generate next-frame predictions.

## 9. Authenticated Agent API

WorldForge provides two authenticated HTTP endpoints for external agents.

Both endpoints require:

```text
X-WorldForge-API-Key: YOUR_API_KEY
```

The server reads the configured key from `WORLDFORGE_AGENT_API_KEY` in `backend/.env`.

### Endpoint 1: Upload Environment

```text
POST /api/agent/upload/
```

Content type:

```text
multipart/form-data
```

Required field:

| Field | Type | Description |
|---|---|---|
| image | File | Environment image |

The image must pass Pillow validation and must not exceed 10 MB (10,485,760 bytes).

Successful response:

**HTTP 201 Created**

The response includes the upload status and image URL.

Uploading an environment resets the session action history.

### Endpoint 2: Execute Simulation Action

```text
POST /api/agent/step/
```

Content type:

```text
application/json
```

Example request:

```json
{
    "action": "W"
}
```

Supported actions:

| Action | Operation |
|---|---|
| W | Move up |
| A | Move left |
| S | Move down |
| D | Move right |
| E | Toggle interaction indicator |

Successful response:

**HTTP 200 OK**

The response includes:

- status
- action
- action_count
- frame_url
- predicted_frame_url
- prediction_error

The actual simulation frame and AI-predicted frame are returned separately.

If AI prediction fails, the simulation can still return the actual frame and report the prediction error.

### API Session Handling

The API uses Django session state.

External clients should:

1. Upload an environment.
2. Preserve the session cookie returned by Django.
3. Execute actions using the same session.
4. Retrieve actual and predicted frame URLs.
5. Continue sending actions with the same session.

### API Error Responses

| HTTP status | Meaning |
|---|---|
| 400 | Invalid request, image or action |
| 401 | Invalid or missing API key |
| 405 | HTTP method not allowed |
| 500 | Simulation processing error |
| 503 | Server API key not configured |

More detailed API documentation is available in:

`docs/PHASE_8_AGENT_API.md`

## 10. Python Agent Client Demo

WorldForge includes an example Python client:

```text
examples/agent_client_demo.py
```

Start the Django server in one PowerShell terminal.

In a second PowerShell terminal, configure the API key for the client:

```powershell
$env:WORLDFORGE_AGENT_API_KEY = (
    Get-Content .\backend\.env |
    Where-Object { $_ -match '^WORLDFORGE_AGENT_API_KEY=' } |
    Select-Object -First 1
) -replace '^WORLDFORGE_AGENT_API_KEY=', ''
```

Run the example client:

```powershell
.\backend\venv\Scripts\python.exe .\examples\agent_client_demo.py --image .\data\environments\bedroom.png
```

The example client:

1. Uploads the selected environment.
2. Preserves the Django session cookie.
3. Executes W, A, S, D and E actions.
4. Displays action counts.
5. Displays actual and predicted frame URLs.
6. Reports prediction errors when applicable.

## 11. Automated Testing

Run the Django simulator test suite from the project root:

```powershell
.\backend\venv\Scripts\python.exe .\backend\manage.py test simulator
```

The verified test suite contains 18 passing tests.

The tests cover:

- Agent authentication
- HTTP method validation
- JSON and action validation
- Missing environment handling
- Simulation actions
- AI prediction failure handling
- Environment upload validation
- Upload size boundary checks

## 12. Technical Documentation

Additional project documentation:

| Document | Description |
|---|---|
| [Phase 6: Autoregressive Optimization](docs/PHASE_6_AUTOREGRESSIVE_OPTIMIZATION.md) | Scheduled sampling and long-horizon evaluation |
| [Phase 7: Real-Time Integration](docs/PHASE_7_REAL_TIME_INTEGRATION.md) | Django dashboard and PyTorch integration |
| [Phase 8: Agent API](docs/PHASE_8_AGENT_API.md) | Authentication, endpoints and agent workflow |
| [Phase 9: Submission Readiness Audit](docs/PHASE_9_SUBMISSION_READINESS_AUDIT.md) | Repository hygiene, runtime assets and final verification |
| [Final Verification Report](docs/FINAL_VERIFICATION.md) | Fresh-clone setup and verification results |

## 13. Current Limitations

- The simulator currently uses a 2D environment representation.
- The E action toggles a visual indicator rather than implementing complete object interaction.
- Simulation state is reconstructed from session action history.
- AI prediction is performed one step at a time.
- Agent communication uses synchronous HTTP requests.
- Continuous WebSocket streaming is not implemented.
- The current project is configured for local development rather than production deployment.
- Production deployment requires additional security, resource limits and deployment configuration.

## 14. Final Project Status

WorldForge currently provides:

- A Django-based 2D simulation dashboard.
- Six simulation environments.
- Five supported simulation actions.
- A trained action-conditioned PyTorch world model.
- Scheduled-sampling training and long-horizon evaluation.
- Actual-versus-predicted frame display.
- An authenticated external Agent API.
- A Python agent client example.
- Automated Django tests.
- Fresh-clone verification documentation.

The repository has been independently cloned and tested. Django checks, database migrations, all 18 simulator tests and dashboard integration checks passed in the fresh-clone verification.

This verification covers local development setup and execution. It does not constitute a production deployment, load test or security audit.
