# WorldForge: Action-Conditioned Generative World Model Simulator

WorldForge is an AI-powered 2D world simulation project that uses action-conditioned deep learning to predict how an environment may change after an action.

The project combines a Django-based simulation dashboard, a PyTorch world model, generated training data, and an authenticated HTTP API that allows external agents to interact with the simulator.

## 1. Project Features

- **2D Environment Simulation:** Simulate movement across different environments.
- **Action-Conditioned Prediction:** Predict the next environment frame based on the current frame and an action.
- **PyTorch World Model:** Train and evaluate a deep learning model for next-frame prediction.
- **Scheduled Sampling:** Improve autoregressive prediction performance during training.
- **Django Dashboard:** Interact with the simulator through a web interface.
- **Agent API:** Upload environment images and execute simulation actions through authenticated HTTP endpoints.
- **Python Agent Demo:** Example client demonstrating API interaction.
- **Automated Tests:** Django tests covering simulator and API behavior.

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Django | Backend and dashboard |
| Django REST Framework | API framework dependency |
| PyTorch | Deep learning |
| TorchVision | Image transformations |
| NumPy | Numerical operations |
| Pillow | Image processing |
| HTML, CSS, JavaScript | Dashboard interface |

## 3. Project Architecture

```text
WorldForge/
│
├── ai_model/
│   ├── datasets/
│   ├── networks/
│   ├── training/
│   └── testing/
│
├── backend/
│   ├── simulator/
│   │   ├── ai/
│   │   ├── engine/
│   │   ├── static/
│   │   ├── templates/
│   │   ├── tests.py
│   │   └── views.py
│   │
│   ├── worldforge/
│   └── manage.py
│
├── checkpoints/
├── data/
│   └── environments/
│
├── docs/
│   ├── PHASE_6_AUTOREGRESSIVE_OPTIMIZATION.md
│   ├── PHASE_7_REAL_TIME_INTEGRATION.md
│   └── PHASE_8_AGENT_API.md
│
├── examples/
│   └── agent_client_demo.py
│
├── requirements.txt
└── README.md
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
- 128 × 128 image tensors

Action encoding:

| Action | Encoding |
|---|---:|
| W | 0 |
| A | 1 |
| S | 2 |
| D | 3 |
| E | 4 |

## 6. AI Model and Training

WorldForge uses an action-conditioned PyTorch world model to predict the next frame.

The project includes:

- Baseline model training
- Episode-wise training and validation split
- Scheduled sampling
- Long-horizon prediction evaluation
- Environment-wise and action-wise evaluation

The baseline validation MAE was approximately **0.020276**.

The scheduled-sampling long-horizon evaluation reported an MAE of approximately **0.074078**, with an approximately 30.66% improvement over the baseline comparison used in that evaluation.

These metrics come from different evaluation procedures and should not be interpreted as directly interchangeable validation metrics.

## 7. Installation

### Step 1: Clone the repository

```powershell
git clone https://github.com/TanushreePahari/WorldForge.git
cd WorldForge
```

### Step 2: Create a virtual environment

```powershell
py -3.11 -m venv backend\venv
```

### Step 3: Activate the environment

```powershell
.\backend\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
python -m pip install -r requirements.txt
```

PyTorch installation compatibility may depend on the operating system and hardware.

### Step 5: Configure environment variables

Create a