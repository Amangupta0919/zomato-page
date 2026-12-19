# Part B Stage 2 — Cancellation risk
Positive class: cancelled=1. Train counts `{0: 8942, 1: 626}`; test counts `{0: 2235, 1: 157}`. Never-cancelled accuracy=0.9344; no-skill PR-AUC=0.0656.
CV PR-AUC: `{'logistic': 0.24205646390600086, 'forest': 0.23760947583459}`. Chosen model `logistic` by mean CV PR-AUC. Cost-optimal training OOF threshold=0.61; test PR-AUC=0.3399, ROC-AUC=0.8079, precision=0.2135, recall=0.6051, F1=0.3156. Confusion matrix (TN,FP,FN,TP): `[1885, 350, 62, 95]`. Test cost INR/1000=5305.18.
Accuracy hides minority misses; ROC-AUC can look strong despite poor positive retrieval. PR-AUC focuses on positive-class precision and recall.
Saved `models/cancel_pipeline.joblib` and threshold JSON. `refund_issued` and `delivery_time_min` are post-outcome/unavailable at order time and excluded.
