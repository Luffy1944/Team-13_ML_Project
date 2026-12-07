"""Recompute the published pilot metrics from saved output without fitting a model."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from step19_38_sensor_trace_investigation import KEY, ROOT, read_discharges, waveform
from step19_41_revalidate_data_and_features import cycle_features
from step19_42_pilot_endpoint_sensitivity import CONFIG, candidate_endpoints


APPROVED_RUN = ROOT / "results" / "step19_43_pilot_evaluation" / "20261201T111733472888Z"
BASELINE = {"MAE": "20.11", "RMSE": "24.96", "R2": "0.325", "Median_Absolute_Error": "16.54"}
EARLY_FAILURES = {"B0005": 107, "B0006": 61, "B0007": 125, "B0018": 79}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(actual, forecast):
    residual = np.asarray(forecast) - np.asarray(actual)
    absolute = np.abs(residual)
    squared = np.square(residual)
    variance = np.square(actual - actual.mean()).sum()
    return {
        "MAE": absolute.mean(), "RMSE": np.sqrt(squared.mean()),
        "R2": 1 - squared.sum() / variance, "Median_Absolute_Error": np.median(absolute),
    }


def compare_metrics(computed, saved):
    require(all(np.isclose(value, saved[name], rtol=1e-10, atol=1e-10)
                for name, value in computed.items()), "Metrics CSV disagrees with saved predictions")


def report_summary():
    report = ROOT / "results" / "step19_44_rul_pilot_final_report.md"
    return report.read_text(encoding="utf-8").split("## Data and sensor checks", 1)[0]


def verify_aggregates(run):
    saved = pd.read_csv(run / "metrics.csv")
    pooled = saved[saved.Battery_ID.eq("POOLED") & saved.Evaluation.eq("nested_selected")]
    baseline = saved[saved.Battery_ID.eq("POOLED") & saved.Evaluation.eq("battery_held_out")
                     & saved.Report_Model.eq("training_median")]
    require(len(pooled) == len(baseline) == 1, "Missing or ambiguous pooled metric row")
    summary = report_summary()
    for name, reported in BASELINE.items():
        require(f"{pooled.iloc[0][name]:.{len(reported.split('.')[1])}f}" == reported and reported in summary,
                f"Saved aggregate {name} differs from the approved report")
    require(f"{baseline.iloc[0].MAE:.2f}" == "26.50" and "26.50" in summary,
            "Training-median baseline differs from the approved report")
    print("Verified aggregate metrics: MAE 20.11, RMSE 24.96, R2 0.325, training-median MAE 26.50.")


def verify_source(data_dir, approved, definition):
    for battery, rows in approved.groupby("Battery_ID"):
        discharges = read_discharges(data_dir / f"{battery}.mat")
        capacities = {}
        for cycle, (_, discharge) in discharges.items():
            field = waveform(discharge["data"], "Capacity")
            require(field.size <= 1, f"{battery} discharge {cycle}: capacity is not scalar")
            capacities[cycle] = field[0] if field.size else np.nan
        capacity = pd.Series(capacities)
        baseline = capacity.loc[definition["baseline_first_cycle"]:definition["baseline_last_cycle"]]
        require(len(baseline) == 5 and np.isfinite(baseline).all() and baseline.gt(0).all(),
                f"{battery}: missing or invalid baseline")
        threshold = definition["threshold_fraction"] * float(baseline.median())
        endpoint, confirmation = candidate_endpoints(capacity, threshold, definition)["five_consecutive_below"]
        require(endpoint == EARLY_FAILURES[battery], f"{battery}: source endpoint differs")
        for row in rows.itertuples(index=False):
            features = cycle_features(discharges[row.Discharge_Cycle_Number][1]["data"])
            require(all(np.isclose(value, getattr(row, name), rtol=1e-9, atol=1e-9)
                        for name, value in features.items()), f"{battery}: source predictor differs")
        print(f"{battery}: raw baseline {baseline.median():.6f} Ah, EOL {endpoint}, confirmation {confirmation}.")


def verify(run, data_dir):
    config = json.loads((run / "evaluation_config.json").read_text(encoding="utf-8"))
    checked_in_config = json.loads(CONFIG.read_text(encoding="utf-8"))
    require(config == checked_in_config and config["approval"]["endpoint_rule"] == "five_consecutive_below",
            "Preserved run and approved configuration differ")
    definition = config["definition"]
    approved = pd.read_csv(run / "approved_pilot_dataset.csv")
    predictions = pd.read_csv(run / "held_out_predictions.csv")
    saved = pd.read_csv(run / "metrics.csv")
    validation = pd.read_csv(run / "inner_validation.csv")
    require(len(approved) == 348 and not approved.duplicated(KEY).any()
            and set(approved.Battery_ID) == set(EARLY_FAILURES)
            and approved.EOL_Cycle.eq(approved.Battery_ID.map(EARLY_FAILURES)).all()
            and approved.RUL_Cycles.eq(approved.EOL_Cycle - approved.Discharge_Cycle_Number).all()
            and approved.RUL_Cycles.ge(0).all() and approved.Prediction_Time.eq("end_of_discharge").all(),
            "Approved pilot rows, endpoints or target arithmetic differ")
    for battery, rows in approved.groupby("Battery_ID"):
        require(set(rows.Discharge_Cycle_Number) == set(range(7, EARLY_FAILURES[battery] + 1)),
                f"{battery}: prediction-discharge coverage differs")
    selected = predictions[predictions.Evaluation.eq("nested_selected")].merge(
        approved[KEY + ["RUL_Cycles"]], on=KEY, validate="one_to_one", suffixes=("", "_approved"))
    require(len(selected) == len(approved) and selected.RUL_Cycles.eq(selected.RUL_Cycles_approved).all(),
            "Nested held-out rows or targets differ from the approved dataset")
    groups = approved.drop_duplicates("Battery_ID").set_index("Battery_ID").Synchronized_Group.to_dict()
    for row in predictions.itertuples(index=False):
        training = set(row.Training_Batteries.split(","))
        require(row.Battery_ID not in training, "A held-out battery appears in training")
        if row.Evaluation == "acquisition_group_held_out":
            require(all(groups[b] != groups[row.Battery_ID] for b in training),
                    "A held-out acquisition group appears in training")
    for battery, group in selected.groupby("Battery_ID"):
        inner = validation[validation.Outer_Held_Battery.eq(battery)]
        require(len(inner) > 0 and set(group.Model) == {inner.loc[inner.Inner_Macro_MAE.idxmin(), "Model"]},
                f"{battery}: model was not selected by minimum inner validation MAE")
        stored = saved[saved.Battery_ID.eq(battery) & saved.Evaluation.eq("nested_selected")]
        require(len(stored) == 1, f"{battery}: missing saved nested metric")
        compare_metrics(metrics(group.RUL_Cycles, group.Predicted_RUL), stored.iloc[0])
    pooled = metrics(selected.RUL_Cycles, selected.Predicted_RUL)
    stored = saved[saved.Battery_ID.eq("POOLED") & saved.Evaluation.eq("nested_selected")]
    require(len(stored) == 1, "Missing pooled nested metric")
    compare_metrics(pooled, stored.iloc[0])
    published_summary = report_summary()
    for name, reported in BASELINE.items():
        require(f"{pooled[name]:.{len(reported.split('.')[1])}f}" == reported and reported in published_summary,
                f"Final report {name} differs")
    median = predictions[predictions.Evaluation.eq("battery_held_out") & predictions.Model.eq("training_median")]
    require(len(median) == len(approved) and not median.duplicated(KEY).any()
            and f"{metrics(median.RUL_Cycles, median.Predicted_RUL)['MAE']:.2f}" == "26.50"
            and "26.50" in published_summary,
            "Final report training-median baseline differs")
    if data_dir is not None:
        verify_source(data_dir, approved, definition)
    print(f"Verified {len(approved)} approved rows and saved held-out split metadata.")
    print("Pooled nested metrics", ", ".join(f"{name}={value:.6f}" for name, value in pooled.items()))
    print("Verification completed without fitting.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=APPROVED_RUN)
    parser.add_argument("--data-dir", type=Path, help="Optional directory containing the four original pilot MAT files")
    parser.add_argument("--aggregate-only", action="store_true",
                        help="Check the public metric table and report without the local row-level evidence.")
    args = parser.parse_args()
    if args.aggregate_only:
        if args.data_dir is not None:
            parser.error("--data-dir requires the full local evidence check")
        verify_aggregates(args.run)
    else:
        verify(args.run, args.data_dir)


if __name__ == "__main__":
    main()
