# Battery remaining useful life prediction

This project estimates the remaining discharge cycles of four lithium-ion batteries from end-of-discharge measurements. It is a retrospective pilot using NASA cells B0005, B0006, B0007, and B0018.

## Run the result check

Use Python 3.14.3, the version used for the approved runs. From this folder in PowerShell:

```powershell
python -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python -B -m unittest discover -s code -p test_rul_pilot.py -v
& $python -B code/verify_published_pilot.py --aggregate-only
```

The public verification command checks the saved aggregate metrics against the final report and performs no model fitting. A full local check recomputes errors and verifies the 348 targets and split records from the restricted row-level files. The evaluation, endpoint, and feature-extraction scripts are included in `code/`. Rerunning the original full audit and fitting pipeline requires the local MATLAB archive and historical audit workbooks.

With authorized access to the local row-level evidence and the four pilot `.mat` files described in [Dataset access](data/README.md), the full local verification command is:

```powershell
& $python -B code/verify_published_pilot.py --data-dir data
```

## Method and results

The model uses discharge duration and the time-weighted mean of measured terminal voltage. End of life (EOL) is the first discharge in the first run of five consecutive discharges with finite positive capacity at or below 80% of that battery’s median raw capacity across discharges 2–6. RUL equals the EOL discharge ordinal minus the current discharge ordinal. Evaluation starts at discharge 7 and includes the EOL discharge.

The outer evaluation holds out an entire battery. Inner battery-wise validation selects Ridge, Random Forest, Extra Trees, or Gradient Boosting. Two pilot baselines provide comparisons. The primary models exclude capacity, battery identifiers, and future-cycle observations as predictors.

| Saved evaluation | MAE (cycles) | RMSE (cycles) | R² |
| --- | ---: | ---: | ---: |
| Nested model selection | **20.11** | **24.96** | **0.325** |
| Training-median baseline | **26.50** | 32.31 | −0.131 |

Over the four held-out batteries, MAE ranged from 10.67 to 42.64 cycles. For true RUL of 0–10 cycles, predictions overestimated remaining life by about 12.96 cycles on average. Three batteries share synchronized acquisition records, and the pilot has no independent external cohort or deployment model. [Final report](results/step19_44_rul_pilot_final_report.md) · [Saved metrics](results/step19_43_pilot_evaluation/20261201T111733472888Z/metrics.csv) · [Residual diagnostics](results/step19_43_pilot_evaluation/20261201T111733472888Z/residual_diagnostics.png)
