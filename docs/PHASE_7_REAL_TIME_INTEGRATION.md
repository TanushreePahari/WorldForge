
# WorldForge - Phase 7: Real-Time Integration

## 1. Phase Overview

Phase 7 focuses on integrating the trained PyTorch World Model
with the existing Django-based WorldForge simulation dashboard.

The objective is to generate AI-predicted next frames from user
actions and display them separately from the actual simulation.

The original Django dashboard and WorldEngine architecture
are preserved.

## 2. Integration Architecture

The integration contains the following components:

1. Django dashboard
2. JavaScript frontend controls
3. Django REST-style JSON endpoints
4. WorldEngine simulation
5. PyTorch WorldForgeInference service
6. Scheduled Sampling trained checkpoint

### Prediction workflow

1. User uploads an environment image.
2. Django stores the uploaded environment.
3. User starts the simulation.
4. User presses W, A, S, D or E.
5. JavaScript sends the action to Django.
6. Django reconstructs the current WorldEngine state.
7. The current frame is passed to the PyTorch inference service.
8. The model predicts the next frame.
9. WorldEngine independently generates the actual next frame.
10. Django saves both images.
11. The API returns both image URLs.
12. JavaScript displays the actual frame and AI prediction
    in separate dashboard viewports.

## 3. Backend Integration

### AI Inference Service

File:

`backend/simulator/ai/inference.py`

Responsibilities:

- Load the Scheduled Sampling checkpoint.
- Initialize the WorldModel architecture.
- Use CPU-based inference.
- Resize input images to 128 x 128.
- Convert images into PyTorch tensors.
- Encode the requested action.
- Generate the predicted next frame.
- Restore the original image dimensions.
- Reuse the loaded model for subsequent predictions.

Checkpoint:

`checkpoints/worldforge_model_scheduled_sampling.pth`

### Django API

File:

`backend/simulator/views.py`

The existing API endpoints are preserved:

- `/api/upload/`
- `/api/action/`
- `/api/reset/`

The action endpoint now returns:

- `frame_url`: Actual WorldEngine frame.
- `predicted_frame_url`: AI-predicted frame.
- `prediction_error`: Prediction error information, if inference fails.
- `action_count`: Current simulation action count.

AI prediction failure does not prevent the actual WorldEngine
simulation from producing its frame.

## 4. Frontend Integration

Files:

- `backend/simulator/templates/simulator/home.html`
- `backend/simulator/static/simulator/css/style.css`
- `backend/simulator/static/simulator/js/main.js`

Dashboard functionality:

- Environment image upload.
- Start and stop controls.
- Keyboard actions.
- On-screen action buttons.
- Actual simulation viewport.
- Separate AI prediction viewport.
- Action history.
- Simulation reset.
- Prediction panel clearing after reset or new upload.

The JavaScript action queue preserves action request order.

## 5. AI Prediction Quality Experiment

Testing script:

`ai_model/testing/test_dashboard_integration.py`

The experiment evaluates the trained model against
WorldEngine-generated next frames.

### Experimental configuration

| Parameter | Value |
|---|---|
| Environments | 6 |
| Actions | W, A, S, D, E |
| Tests per environment | 5 |
| Total tests | 30 |
| Model | Scheduled Sampling |
| Inference device | CPU |
| Image input size | 128 x 128 |
| Evaluation | One-step prediction |

Each action is evaluated from a fresh environment reset.

### MAE Metric

Mean Absolute Error (MAE) measures the average absolute
pixel difference between the actual and predicted images.

The normalized MAE is calculated as:

MAE = Mean Absolute Pixel Difference / 255

A lower MAE indicates a closer pixel-level prediction.

## 6. Experimental Results

### Overall results

| Metric | Result |
|---|---:|
| Total tests | 30 |
| Successful tests | 30 |
| Failed tests | 0 |
| Overall average MAE | 0.082222 |

### Environment-wise results

| Environment | Average MAE |
|---|---:|
| Bedroom | 0.073210 |
| Kitchen | 0.066828 |
| Landscape | 0.096155 |
| Livingroom | 0.075630 |
| Office | 0.099517 |
| Warehouse | 0.081991 |

Kitchen recorded the lowest average MAE.
Office recorded the highest average MAE.

The overall normalized MAE was approximately 8.22%.

These results represent pixel-level prediction error,
not classification accuracy or model accuracy percentage.

## 7. Visual Comparison Results

The experiment generated 30 visual comparison images.

Each comparison contains:

1. Current environment frame.
2. Actual next WorldEngine frame.
3. AI-predicted next frame.

Output directory:

`outputs/dashboard_integration/comparisons/`

CSV report:

`outputs/dashboard_integration/dashboard_integration_results.csv`

Visual inspection of the bedroom W comparison showed
that the predicted and actual frames appeared visually similar.

## 8. Important Limitations

1. Testing covers six existing environments only.
2. Each action is tested independently from a fresh reset.
3. The experiment evaluates one-step predictions.
4. It does not measure browser-to-server latency.
5. It does not establish generalization to unseen environments.
6. The environment background remains static.
7. Player movement is represented by a visual marker.
8. The E action toggles interaction state rather than
   performing complex object interaction.
9. Pixel-level similarity does not establish physical
   correctness or full world understanding.

The current integration uses synchronous HTTP requests.
It is not a WebSocket-based continuous streaming system.

## 9. Verification

The following checks were completed:

- Python syntax check for Django views.
- Django system check.
- AI inference service successfully loaded.
- WorldEngine frame prediction test.
- Dashboard environment upload test.
- Dashboard action test.
- AI prediction viewport test.
- W, A, S, D and E action tests.
- Reset functionality test.
- 30/30 prediction quality tests successful.
- CSV report generated.
- 30 visual comparisons generated.

Django system check result:

`System check identified no issues (0 silenced).`

## 10. Conclusion

Phase 7 has successfully connected the trained PyTorch
WorldForge model to the original Django simulation dashboard.

The system can receive user actions, generate actual
simulation frames, independently predict next frames,
and display both results.

The 30-test experiment completed without failures and
produced an overall normalized MAE of 0.082222.

This establishes a working one-step AI prediction
integration within the current prototype.

Further work is required for continuous streaming,
latency optimization, unseen environment testing,
and more realistic world interactions.
