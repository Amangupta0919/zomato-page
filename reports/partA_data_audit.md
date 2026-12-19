# Part A — Data audit
## Cleaning log
| Step | Rows | Missing cells |
|---|---:|---:|
| raw | 12400 | 1245 |\n| deduplicate | 12000 | 1200 |\n| standardise strings | 12000 | 1440 |\n| correct types | 12000 | 1440 |\n| remove impossible values | 11960 | 1437 |
| Outlier flags | train=124; test=30 | fences=(-589.0, 2059.0) |
| Imputation | train/test missing after imputation: 0/0 | 0 |
Cleaned rows: **11960**. Split is stratified by `cancelled`, seed 42; all learned statistics below use training only.
## Exploratory analysis
Delivery-time skew=0.7543; order-value skew=10.4566. Correlates: {'distance_km': 0.7820053774561737, 'prep_time_min': 0.370282423991802, 'rider_load': 0.1914502981866998}.
## Statistical tests
- Weather normality Shapiro clear W=0.9707, p=1.325e-06; rain W=0.9421, p=0.0001912. Selected Mann–Whitney U; statistic=14673.0000, p=0.001288.
- City comparison one-way ANOVA F=0.6622, p=0.6182.
- Payment/cancellation chi-square=182.2249, p=2.917e-39; observed:\n\n| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |\n\nExpected:\n\n|    |        0 |        1 |
|---:|---------:|---------:|
|  0 | 1810.27  | 126.731  |
|  1 | 1701.86  | 119.142  |
|  2 | 4577.54  | 320.459  |
|  3 |  852.331 |  59.6689 |\nAssociation is not causation because confounders and operational factors may affect both variables.
- Mean ETA 95% CI: [53.625, 54.208] minutes. A 95% procedure captures the true mean in 95% of repeated samples. Type I error is falsely claiming a weather difference; Type II is missing a real difference.
## Pandas/NumPy validation
Per-city >60 min percentages: {'Bengaluru': 30.28541226215645, 'Delhi': 30.71965628356606, 'Hyderabad': 29.197922677437973, 'Mumbai': 30.10854176498348, 'Pune': 30.020387359836903}; 5x3 mean matrix (cities ['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune'], weather ['clear', 'rain', 'heavy_rain']):\n\n[[51.683033033033034, 57.987857142857145, 65.61642857142857], [51.3877300613497, 57.21320293398534, 64.71409395973156], [51.41801441152922, 56.65041095890411, 65.83865546218487], [51.49547270306258, 58.14988399071925, 64.61129032258064], [51.621428571428574, 57.21518691588785, 67.69382716049384]]
