# sumo_pilot

Seeds 10000–10142, 4 units, odd seeds use the held-out back-streets driver. Raw rows: `reports/sumo_pilot.jsonl`.

| Demand | Coverage | Method | Intercepted | 95% CI | Median escape s | Units parked / ep |
|---|---|---|---|---|---|---|
| normal | 30% | **Proposed** | 38/143 = 27% | 20%–34% | 441 | 0.03 |
| normal | 30% | B2 plan once | 36/143 = 25% | 19%–33% | 439 | 0.00 |
| normal | 30% | B1 checkpoints | 17/143 = 12% | 8%–18% | 432 | 0.00 |
| normal | 30% | B0 chase | 13/143 = 9% | 5%–15% | 463 | 0.02 |
| peak | 30% | **Proposed** | 34/143 = 24% | 18%–31% | 487 | 0.03 |
| peak | 30% | B2 plan once | 31/143 = 22% | 16%–29% | 505 | 0.00 |
| peak | 30% | B1 checkpoints | 13/143 = 9% | 5%–15% | 500 | 0.00 |
| peak | 30% | B0 chase | 9/143 = 6% | 3%–12% | 525 | 0.01 |

Failed episodes: 0 of 1144.

Progress towards 200 chases per cell, paired on the same seeds:

| Demand | Coverage | Chases per cell | Proposed | B2 plan once | Proposed vs B2, W / L, p |
|---|---|---|---|---|---|
| normal | 30% | 143 of 200 | 27% (20%–34%) | 25% (19%–33%) | 19 / 17, p = 0.87 |
| peak | 30% | 143 of 200 | 24% (18%–31%) | 22% (16%–29%) | 16 / 13, p = 0.71 |
