"""Validate the pilot dataset and, only after approval, run grouped evaluation."""

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from step19_42_pilot_endpoint_sensitivity import (
    CONFIG, FEATURE_SETS, FEATURE_VERSION, KEY, LABEL_VERSION, ROOT, RULES,
    candidate_endpoints, initialize_logging, new_run, sha256, write_json,
)

OUTPUT = ROOT / "results" / "step19_43_pilot_evaluation"


def load_validated_scenarios(dataset, config):
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    source = dataset / "provisional_pilot_scenarios.csv"
    definition = config["definition"]
    if (manifest["definition"] != definition or manifest["feature_version"] != FEATURE_VERSION or
            manifest["label_version"] != LABEL_VERSION or manifest["scenario_sha256"] != sha256(source)):
        raise ValueError("Dataset manifest, version or hash does not match")
    audit = ROOT / manifest["audit_run"]
    for name, expected in manifest["inputs_sha256"].items():
        if sha256(audit / name) != expected:
            raise ValueError(f"Audit input was changed: {name}")
    scenarios = pd.read_csv(source)
    source_capacity = pd.read_csv(audit / "verified_discharge_cycles.csv").set_index(KEY)
    audited_features = pd.read_csv(audit / "candidate_features.csv").set_index(KEY)
    cohort = definition["cohort"]
    first = definition["baseline_first_cycle"]
    last = definition["baseline_last_cycle"]
    groups = {b: details["synchronized_group"] for b, details in cohort.items()}
    if (scenarios.duplicated(["Endpoint_Rule", *KEY]).any() or
            set(scenarios.Endpoint_Rule) != set(RULES) or set(scenarios.Battery_ID) != set(cohort) or
            not scenarios.Feature_Version.eq(FEATURE_VERSION).all() or
            not scenarios.Label_Version.eq(LABEL_VERSION).all() or
            not scenarios.Label_Status.eq("PROVISIONAL_REQUIRES_APPROVAL").all() or
            not scenarios.Prediction_Time.eq(definition["prediction_time"]).all() or
            not scenarios.Synchronized_Group.eq(scenarios.Battery_ID.map(groups)).all() or
            not scenarios.RUL_Cycles.eq(scenarios.EOL_Cycle - scenarios[KEY[1]]).all() or
            not scenarios.RUL_Cycles.ge(0).all()):
        raise ValueError("Unexpected cohort, duplicate keys, EOL arithmetic or protocol")
    for battery, cells in scenarios.groupby("Battery_ID"):
        capacity = source_capacity.loc[battery, "Capacity_Ah"]
        threshold = float(capacity.loc[first:last].median()) * definition["threshold_fraction"]
        expected = candidate_endpoints(capacity, threshold, definition)
        if set(cells.Endpoint_Rule) != set(RULES):
            raise ValueError(f"Missing endpoint scenario for {battery}")
        for rule, rows in cells.groupby("Endpoint_Rule"):
            endpoint, _ = expected[rule]
            if (not rows.EOL_Cycle.eq(endpoint).all() or
                    set(rows[KEY[1]]) != set(range(last + 1, endpoint + 1))):
                raise ValueError(f"Row coverage or adjudication differs for {battery} / {rule}")
    feature_names = FEATURE_SETS["duration_voltage_temperature"]
    keys = pd.MultiIndex.from_frame(scenarios[KEY])
    if not np.allclose(scenarios[feature_names], audited_features.loc[keys, feature_names],
                       rtol=1e-9, atol=1e-9, equal_nan=True):
        raise ValueError("Pilot predictor values differ from the audited source features")
    return scenarios


def partitions(rows, grouping):
    for held in sorted(rows[grouping].unique()):
        test = rows[rows[grouping].eq(held)]
        train = rows[rows[grouping].ne(held)]
        if train.empty or test.empty or set(train.Battery_ID) & set(test.Battery_ID):
            raise ValueError(f"Invalid split for {held}")
        yield held, train, test


def estimators(seed):
    return {
        "training_median": DummyRegressor(strategy="median"),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1)),
        "random_forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed),
        "extra_trees": ExtraTreesRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=100, max_depth=2, random_state=seed),
    }


def predict(name, train, test, predictors, seed):
    if name == "median_eol_minus_cycle":
        per_battery = train.groupby("Battery_ID").EOL_Cycle.first()
        return (per_battery.median() - test[KEY[1]]).to_numpy(dtype=float)
    model = estimators(seed)[name]
    model.fit(train[predictors], train.RUL_Cycles)
    return model.predict(test[predictors])


def errors(actual, predicted):
    residual = np.asarray(predicted) - np.asarray(actual)
    return {
        "Rows": len(residual),
        "MAE": np.abs(residual).mean(),
        "RMSE": np.sqrt(np.mean(residual ** 2)),
        "R2": r2_score(actual, predicted) if len(residual) > 1 and np.ptp(actual) > 0 else np.nan,
        "Median_Absolute_Error": np.median(np.abs(residual)),
        "Bias": residual.mean(),
    }


def choose_inside_development(dev, predictors, seed, names):
    scores = {}
    for name in names:
        fold_maes = [
            errors(val.RUL_Cycles, np.maximum(predict(name, fit, val, predictors, seed), 0))["MAE"]
            for _, fit, val in partitions(dev, "Battery_ID")
        ]
        scores[name] = float(np.mean(fold_maes))
    return min(scores, key=scores.get), scores


def prediction_rows(name, train, test, predictors, seed, evaluation, feature_set, held):
    raw = predict(name, train, test, predictors, seed)
    frame = test[[*KEY, "RUL_Cycles"]].copy()
    return frame.assign(
        Evaluation=evaluation, Feature_Set=feature_set, Held_Group=held, Model=name,
        Training_Batteries=",".join(sorted(train.Battery_ID.unique())),
        Raw_Prediction=raw, Predicted_RUL=np.maximum(raw, 0),
    )


def evaluate(run, scenarios, config):
    rule = config["approval"]["endpoint_rule"]
    rows = scenarios[scenarios.Endpoint_Rule.eq(rule)].copy()
    seed = config["evaluation"]["random_seed"]
    primary_key = config["evaluation"]["primary_feature_set"]
    primary = FEATURE_SETS[primary_key]
    names = [*estimators(seed), "median_eol_minus_cycle"]
    records, selections = [], []
    for held, dev, test in partitions(rows, "Battery_ID"):
        selected, scores = choose_inside_development(dev, primary, seed, list(estimators(seed))[1:])
        for name in names:
            frame = prediction_rows(name, dev, test, primary, seed, "battery_held_out", primary_key, held)
            records.append(frame)
            if name == selected:
                records.append(frame.assign(Evaluation="nested_selected"))
        selections.extend({"Outer_Held_Battery": held, "Model": name, "Inner_Macro_MAE": score,
                           "Selected": name == selected} for name, score in scores.items())
        for key in config["evaluation"]["feature_sensitivity_sets"]:
            for name in list(estimators(seed))[1:]:
                records.append(prediction_rows(name, dev, test, FEATURE_SETS[key], seed,
                                               "feature_sensitivity", key, held))
    for held, fit, test in partitions(rows, "Synchronized_Group"):
        for name in names:
            records.append(prediction_rows(name, fit, test, primary, seed, "acquisition_group_held_out", primary_key, held))
    predictions = pd.concat(records, ignore_index=True)
    predictions["Residual"] = predictions.Predicted_RUL - predictions.RUL_Cycles
    predictions["Negative_Raw_Prediction"] = predictions.Raw_Prediction.lt(0)
    predictions["True_RUL_Range"] = pd.cut(predictions.RUL_Cycles, [-1, 10, 30, 60, np.inf],
                                          labels=["0–10", "11–30", "31–60", "61+"])
    for frame in records:
        if set(frame.Battery_ID) & set(frame.Training_Batteries.iloc[0].split(",")):
            raise ValueError("Battery contamination in predictions")

    # The nested procedure can select different models across different outer folds.
    reports = predictions.assign(Report_Model=predictions.Model.where(
        predictions.Evaluation.ne("nested_selected"), "inner_selected_procedure"))
    metrics = []
    grouping = ["Evaluation", "Feature_Set", "Report_Model"]
    for keys, part in reports.groupby(grouping, sort=False):
        for battery, g in part.groupby("Battery_ID"):
            metrics.append({**dict(zip(grouping, keys)), "Battery_ID": battery,
                            **errors(g.RUL_Cycles, g.Predicted_RUL),
                            "Negative_Raw_Predictions": int(g.Negative_Raw_Prediction.sum())})
        metrics.append({**dict(zip(grouping, keys)), "Battery_ID": "POOLED",
                        **errors(part.RUL_Cycles, part.Predicted_RUL),
                        "Macro_Battery_MAE": part.groupby("Battery_ID").Residual.apply(
                            lambda x: x.abs().mean()).mean(),
                        "Negative_Raw_Predictions": int(part.Negative_Raw_Prediction.sum())})
    baseline = predictions[predictions.Evaluation.eq("nested_selected")]
    if len(baseline) != len(rows) or baseline.duplicated(KEY).any():
        raise ValueError("Nested prediction coverage differs from the approved cohort")
    sensitivities = []
    for alternative, table in scenarios.groupby("Endpoint_Rule"):
        matched = baseline[[*KEY, "Predicted_RUL"]].merge(table[[*KEY, "RUL_Cycles"]], on=KEY, validate="one_to_one")
        for battery, g in matched.groupby("Battery_ID"):
            sensitivities.append({"Endpoint_Rule": alternative, "Battery_ID": battery,
                                  **errors(g.RUL_Cycles, g.Predicted_RUL)})
    model_fields = [*KEY, "Prediction_Time", "Feature_Version", "Synchronized_Group", "Endpoint_Rule",
                    "EOL_Cycle", "RUL_Cycles", *FEATURE_SETS["duration_voltage_temperature"]]
    rows[model_fields].assign(Label_Version="19.43-approved-pilot").to_csv(
        run / "approved_pilot_dataset.csv", index=False)
    predictions.to_csv(run / "held_out_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(run / "metrics.csv", index=False)
    pd.DataFrame(selections).to_csv(run / "inner_validation.csv", index=False)
    pd.DataFrame(sensitivities).to_csv(run / "endpoint_sensitivity_fixed_predictions.csv", index=False)
    prediction_groups = ["Evaluation", "Feature_Set", "Model", "Battery_ID"]
    predictions.groupby([*prediction_groups, "True_RUL_Range"], observed=True).Residual.agg(
        Rows="size", Bias="mean", MAE=lambda x: x.abs().mean()).to_csv(run / "residuals_by_rul.csv")
    predictions.assign(Cycle_Range=pd.cut(predictions[KEY[1]], [0, 25, 50, 75, 100, np.inf],
                                         labels=["1–25", "26–50", "51–75", "76–100", "101+"])).groupby(
        [*prediction_groups, "Cycle_Range"], observed=True).Residual.agg(
            Rows="size", Bias="mean", MAE=lambda x: x.abs().mean()).to_csv(run / "residuals_by_cycle.csv")
    write_json(run / "evaluation_config.json", config)

    fig, grid = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for battery, g in baseline.groupby("Battery_ID"):
        grid[0, 0].scatter(g.RUL_Cycles, g.Predicted_RUL, s=10, label=battery)
        grid[1, 0].scatter(g[KEY[1]], g.Residual, s=10)
        grid[1, 1].scatter(g.RUL_Cycles, g.Residual, s=10)
    limit = float(max(baseline.RUL_Cycles.max(), baseline.Predicted_RUL.max()))
    grid[0, 0].plot([0, limit], [0, limit], color="gray", ls="--")
    grid[0, 0].set(xlabel="Recorded-endpoint RUL", ylabel="Predicted RUL")
    grid[0, 0].legend()
    grid[0, 1].hist(baseline.Residual, bins=18)
    grid[0, 1].set(xlabel="Residual (cycles)", ylabel="Count")
    grid[1, 0].set(xlabel="Discharge ordinal", ylabel="Residual (cycles)")
    grid[1, 1].set(xlabel="Recorded-endpoint RUL", ylabel="Residual (cycles)")
    fig.suptitle("Four-battery retrospective pilot · nested held-out predictions")
    fig.savefig(run / "residual_diagnostics.png", dpi=150)
    plt.close(fig)
    logging.info("Saved battery-wise retrospective pilot evaluation for rule %s", rule)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-run", type=Path, required=True)
    parser.add_argument("--preflight", action="store_true", help="Validate inputs and splits without fitting")
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    approval = config["approval"]
    approved = approval["endpoint_rule"] in RULES and bool(str(approval["decision_reference"] or "").strip())
    if not args.preflight and not approved:
        parser.exit(2, "Training blocked. The pilot endpoint rule requires explicit scientific approval.\n")
    scenarios = load_validated_scenarios(args.dataset_run, config)
    checked_sets = {config["evaluation"]["primary_feature_set"], *config["evaluation"]["feature_sensitivity_sets"]}
    for key in checked_sets:
        if not np.isfinite(scenarios[FEATURE_SETS[key]].to_numpy()).all():
            raise ValueError(f"Missing permitted predictors in {key}")
    for _, rows in scenarios.groupby("Endpoint_Rule"):
        for _, dev, _ in partitions(rows, "Battery_ID"):
            list(partitions(dev, "Battery_ID"))
        list(partitions(rows, "Synchronized_Group"))
    if args.preflight:
        print(f"Validated {len(scenarios)} scenario rows and grouped splits. "
              f"Training approval recorded: {approved}.")
        return 0
    run = new_run(OUTPUT)
    initialize_logging(run)
    try:
        evaluate(run, scenarios, config)
    except Exception:
        logging.exception("Pilot evaluation stopped. Preserve partial artifacts for diagnosis.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
