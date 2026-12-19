# Part C — Customer intelligence
K-means WCSS table: `[(2, 3587.0425190188807, nan), (3, 900.6426465781279, nan), (4, 811.7905020877683, nan), (5, 741.7513260590499, nan), (6, 702.1486644206338, nan), (7, 667.2130756873131, nan)]`. Selected K=3 as a practical balance for the three latent behavioural patterns. Segment profiles:\n\n|   segment |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |
|----------:|-----------------:|----------------------:|--------------:|-------------------:|
|         0 |          5.07598 |               647.268 |      0.150118 |          0.401598  |
|         1 |          3.06304 |               280.618 |      0.100843 |          0.0544537 |
|         2 |          9.00789 |               421.314 |      0.45079  |          0.0974194 |\n\nPCA explained variance `[0.534105293221832, 0.40457349590366415, 0.033699143225397764, 0.027622067649106036]`.
Anomaly metrics (flagged, TP, precision, recall, F1): `[('zscore', (120, 120, 1.0, 1.0, 1.0)), ('IQR', (156, 120, 0.7692307692307693, 1.0, 0.8695652173913043)), ('isolation_forest', (120, 117, 0.975, 0.975, 0.975))]`.
Interactions sparsity=0.9179; global mean RMSE=1.1751; item-based RMSE=1.0055.
