\# WorldForge — Phase 6: Autoregressive Generation \& Optimization



\## 1. Overview



Phase 6 focuses on improving the stability and quality of sequential world predictions in WorldForge.



The primary challenge addressed in this phase is autoregressive error accumulation: prediction errors can increase when a model repeatedly uses its own previous predictions as input.



We implemented and evaluated Scheduled Sampling as an improvement over the baseline action-conditioned world model.



\## 2. Objectives



\- Evaluate autoregressive prediction performance.

\- Compare Teacher Forcing and Autoregressive prediction.

\- Investigate prediction drift over multiple steps.

\- Implement Scheduled Sampling training.

\- Compare baseline and Scheduled Sampling models.

\- Evaluate long-horizon predictions across multiple environments.

\- Generate visual comparisons for qualitative inspection.



\## 3. Experiments and Testing



The following experiments were conducted:



1\. Baseline autoregressive prediction.

2\. Player tracking and movement evaluation.

3\. Interaction-state tracking.

4\. Teacher Forcing versus Autoregressive evaluation.

5\. Scheduled Sampling training.

6\. Baseline versus Scheduled Sampling comparison.

7\. Long-horizon prediction evaluation.



\## 4. Scheduled Sampling Implementation



A separate training script was created:



`ai\_model/training/train\_scheduled\_sampling.py`



The experimental model was initialized using the baseline checkpoint.



Training configuration:



\- Training epochs: 10

\- Learning rate: 0.0001

\- Device: CPU

\- Initial prediction probability: 0.10

\- Final prediction probability: 0.50

\- Dataset: WorldForge generated dataset

\- Data splitting: Episode-wise training and validation split



The probability of using model-generated predictions as subsequent inputs increased during training.



The baseline checkpoint was preserved, and the experimental model was saved separately.



\## 5. Long-Horizon Evaluation



Testing script:



`ai\_model/testing/test\_long\_horizon\_prediction.py`



Evaluation configuration:



\- Environments: 6

\- Rollouts per environment: 3

\- Prediction steps per rollout: 30

\- Total prediction steps: 540

\- Evaluation method: Autoregressive prediction

\- Metric: Mean Absolute Error (MAE)



Both models generated predictions independently, feeding their own previous predictions into subsequent steps.



\### Overall results



| Metric | Baseline | Scheduled Sampling |

|---|---:|---:|

| Average MAE | 0.106840 | 0.074078 |

| Total predictions | 540 | 540 |



Scheduled Sampling achieved approximately 30.66% lower average MAE than the baseline model.



Scheduled Sampling achieved lower MAE in all 540 evaluated prediction steps.



\### Improvement by prediction horizon



| Prediction steps | Baseline MAE | Scheduled MAE | Improvement |

|---|---:|---:|---:|

| 1–10 | 0.059600 | 0.037462 | 37.14% |

| 11–20 | 0.118245 | 0.078720 | 33.43% |

| 21–30 | 0.142674 | 0.106052 | 25.67% |



Both models experienced increasing prediction error at longer horizons. Scheduled Sampling maintained a lower MAE across all three horizon groups.



\## 6. Environment-wise Results



| Environment | Baseline MAE | Scheduled MAE | Improvement |

|---|---:|---:|---:|

| Bedroom | 0.109516 | 0.073095 | 33.26% |

| Kitchen | 0.113086 | 0.074188 | 34.40% |

| Landscape | 0.102217 | 0.079815 | 21.92% |

| Livingroom | 0.102752 | 0.074409 | 27.58% |

| Office | 0.092839 | 0.067323 | 27.48% |

| Warehouse | 0.120627 | 0.075637 | 37.30% |



\## 7. Visual Comparison



Visualization script:



`ai\_model/testing/visualize\_long\_horizon.py`



The comparison images show three columns:



\- Actual Engine

\- Baseline Model

\- Scheduled Sampling Model



Four checkpoints were captured:



\- Step 1

\- Step 10

\- Step 20

\- Step 30



Visual comparisons were generated for all six environments.



Output directory:



`outputs/long\_horizon\_prediction/visual\_comparison/`



Generated files:



\- bedroom\_rollout\_1\_comparison.png

\- kitchen\_rollout\_1\_comparison.png

\- landscape\_rollout\_1\_comparison.png

\- livingroom\_rollout\_1\_comparison.png

\- office\_rollout\_1\_comparison.png

\- warehouse\_rollout\_1\_comparison.png



These images support qualitative comparison of prediction quality over time.



\## 8. Key Findings



\- Autoregressive prediction can accumulate errors over longer sequences.

\- Scheduled Sampling improved average MAE in the evaluated experiments.

\- The improvement was observed across all six existing environments.

\- Scheduled Sampling achieved lower MAE in all 540 long-horizon prediction steps.

\- Prediction quality still degrades with increasing prediction horizon.



\## 9. Limitations



\- Evaluation used six existing environments.

\- The long-horizon experiment used three rollouts per environment.

\- Visual comparisons show one rollout per environment.

\- Results do not establish generalization to unseen environments.

\- The current simulator primarily models visual movement and a simple interaction state.

\- The E action toggles interaction mode; it does not implement complex object interactions or physical world dynamics.

\- Long-horizon prediction drift has not been eliminated.



\## 10. Conclusion



Phase 6 experiments demonstrate that Scheduled Sampling improves autoregressive prediction performance compared with the baseline model under the tested conditions.



The long-horizon experiment achieved a 30.66% reduction in average MAE across 540 predictions in six environments.



These results provide an experimental foundation for the next development phase: real-time streaming and integration of the AI model with the Django-based WorldForge simulator.



\*\*Phase status:\*\* Experiments completed; final code review, testing, and Git checkpoint pending.
