# Part B Stage 1 — ETA regression
Target `delivery_time_min`; baseline is the training mean. Test baseline RMSE=14.750 minutes; chosen Ridge RMSE=4.926; reduction=66.6%; 30% target met.
Chosen parameters: `{'model__alpha': 1}`. Test MAE=3.555; R2=0.8884. Residual mean=-0.004; SD=4.926.
Features exclude order_id, customer_id, order_ts raw, target, cancelled and refund_issued. `prep_time_min` and `rider_load` are retained as order-time operational signals in this synthetic setup. Frequency counts are computed from training orders only.
Saved `models/eta_pipeline.joblib` (3534 bytes), SHA-256 `e4b4c0397a9bd4fd004ca5b2c8acec9adafb5061fa32eb47141320fac2db06e9`. Never load a model from an untrusted source.
