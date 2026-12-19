# Decision records

1. Context: no paid model API. Decision: deterministic local support fallback. Consequence: reproducible but less fluent.
2. Context: synthetic training set. Decision: fixed seed 42. Consequence: reproducible evaluation.
3. Context: post-outcome fields. Decision: exclude refund and delivery outcome from serving features. Consequence: lower leakage risk.

## Risk register
- Synthetic-to-real generalisation: high; validate on representative data.
- False cancellation flags: medium; human review and cost monitoring.
- Privacy leakage: medium; never log raw requests.
