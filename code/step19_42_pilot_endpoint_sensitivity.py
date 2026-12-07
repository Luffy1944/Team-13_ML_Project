"""Build separately versioned provisional endpoint scenarios from audited source capacity."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from step19_41_revalidate_data_and_features import (
    EXPANDED, FEATURE_VERSION, KEY, PRIMARY, ROOT, initialize_logging, new_run, sha256, write_json,
)


CONFIG = Path(__file__).resolve().with_name("rul_pilot_config.json")
OUTPUT = ROOT / "results" / "step19_42_pilot_endpoint_sensitivity"
LABEL_VERSION = "19.42-provisional"
RULES = ("first_crossing", "five_consecutive_below", "isolated_rebound", "below_through_last")
FEATURE_SETS = {
    "duration": [PRIMARY[0]], "duration_voltage": PRIMARY, "duration_voltage_temperature": EXPANDED,
}


def candidate_endpoints(capacity, threshold, definition):
    # The verified source index contains one row per physical discharge ordinal.
    if not np.array_equal(capacity.index, np.arange(1, len(capacity) + 1)):
        raise ValueError("Capacity evidence has missing or nonsequential cycle keys")
    qualifying = capacity.notna() & np.isfinite(capacity) & capacity.gt(0)
    below = qualifying & capacity.le(threshold)
    candidates = below.index[below & (below.index > definition["baseline_last_cycle"])]
    confirmed = dict.fromkeys(RULES, (None, None))
    if not len(candidates):
        return confirmed
    first = int(candidates[0])
    confirmed["first_crossing"] = (first, first)
    length = definition["confirmation_cycles"]
    horizon = definition["isolated_rebound_window"]
    last = capacity.index[-1]
    for cycle in candidates:
        cycle = int(cycle)
        trailing = below.loc[cycle:cycle + length - 1]
        if confirmed["five_consecutive_below"][0] is None and len(trailing) == length and trailing.all():
            confirmed["five_consecutive_below"] = (cycle, cycle + length - 1)
        window = below.loc[cycle:cycle + horizon - 1]
        if (confirmed["isolated_rebound"][0] is None and len(window) == horizon and
                qualifying.loc[window.index].all() and int((~window).sum()) <= 1):
            confirmed["isolated_rebound"] = (cycle, cycle + horizon - 1)
        tail = below.loc[cycle:]
        if confirmed["below_through_last"][0] is None and len(tail) >= length and tail.all():
            confirmed["below_through_last"] = (cycle, int(last))
    return confirmed


def build_scenarios(run, audit, config):
    definition = config["definition"]
    lo, hi = definition["baseline_first_cycle"], definition["baseline_last_cycle"]
    cycle_path = audit / "verified_discharge_cycles.csv"
    features_path = audit / "candidate_features.csv"
    history = pd.read_csv(cycle_path).set_index(KEY)
    features = pd.read_csv(features_path).set_index(KEY)
    if not history.index.is_unique or not features.index.is_unique or not history.index.equals(features.index):
        raise ValueError("Audit cycle and feature identifiers differ or are duplicated")
    env = features.loc[list(definition["cohort"])].reset_index()
    temp = history.loc[list(definition["cohort"]), "Ambient_Temperature"]
    if not temp.eq(24).all():
        raise ValueError("Pilot source temperature differs from the verified cohort")
    env = env[env.Discharge_Cycle_Number.gt(hi)].copy()
    env["Prediction_Time"] = definition["prediction_time"]
    env["Feature_Version"] = FEATURE_VERSION
    env["Synchronized_Group"] = env.Battery_ID.map({
        b: v["synchronized_group"] for b, v in definition["cohort"].items()
    })
    env["Primary_Features_Available"] = env[PRIMARY].notna().all(axis=1)

    definitions, scenario_rows = [], []
    fractions = [definition["threshold_fraction"], *definition["sensitivity_fractions"]]
    for battery in [*definition["cohort"], *definition["comparison_only"]]:
        cap = history.loc[battery, "Capacity_Ah"].sort_index()
        baseline_data = cap.loc[lo:hi]
        if len(baseline_data) != hi - lo + 1 or not (np.isfinite(baseline_data) & baseline_data.gt(0)).all():
            raise ValueError(f"{battery}: missing or nonpositive baseline capacity")
        baseline = float(baseline_data.median())
        pilot = battery in definition["cohort"]
        for fraction in fractions:
            threshold = baseline * fraction
            for rule, (event, confirmation) in candidate_endpoints(cap, threshold, definition).items():
                definitions.append({
                    "Battery_ID": battery, "Endpoint_Rule": rule, "Threshold_Fraction": fraction,
                    "Baseline_First_Cycle": lo, "Baseline_Last_Cycle": hi,
                    "Baseline_Readings_Ah": json.dumps(baseline_data.to_dict()),
                    "Baseline_Ah": baseline, "Threshold_Ah": threshold,
                    "Candidate_EOL_Cycle": event, "Confirmation_Cycle": confirmation,
                    "Capacity_At_Candidate_Ah": cap.loc[event] if event else np.nan,
                    "Next_Capacity_Ah": cap.get(event + 1, np.nan) if event else np.nan,
                    "Last_Source_Cycle": cap.index[-1],
                    "Subsequent_Above_Threshold": int(cap.loc[event + 1:].gt(threshold).sum()) if event else None,
                    "Review_Status": "PROVISIONAL_PILOT" if pilot else "UNRESOLVED_DIAGNOSTIC_ONLY",
                })
                if not pilot or fraction != definition["threshold_fraction"] or event is None:
                    continue
                cycles = env.loc[(env.Battery_ID == battery) & env.Discharge_Cycle_Number.le(event)].copy()
                cycles["Recorded_Capacity_Ah"] = cap.reindex(cycles.Discharge_Cycle_Number).to_numpy()
                cycles["EOL_Cycle"] = event
                cycles["RUL_Cycles"] = event - cycles.Discharge_Cycle_Number
                cycles["Endpoint_Rule"] = rule
                cycles["Label_Version"] = LABEL_VERSION
                cycles["Label_Status"] = "PROVISIONAL_REQUIRES_APPROVAL"
                scenario_rows.append(cycles)
    table = pd.DataFrame(definitions)
    scenario_data = pd.concat(scenario_rows, ignore_index=True)
    if scenario_data.duplicated(["Endpoint_Rule", *KEY]).any():
        raise ValueError("Duplicate provisional target keys")
    if not (scenario_data.RUL_Cycles.ge(0) & scenario_data.Discharge_Cycle_Number.gt(hi)).all():
        raise ValueError("Provisional arithmetic or prediction window failed")
    if not scenario_data.groupby("Endpoint_Rule").Battery_ID.nunique().eq(len(definition["cohort"])).all():
        raise ValueError("Incomplete cohort coverage in scenario targets")

    splits = []
    for b in definition["cohort"]:
        rest = [candidate for candidate in definition["cohort"] if candidate != b]
        splits.append({"Outer_Test_Battery": b, "Outer_Development_Batteries": ", ".join(rest),
                       "Inner_Validation_Batteries_One_Per_Fold": ", ".join(rest)})
    table.to_csv(run / "endpoint_sensitivity.csv", index=False)
    warning = "These scenario data are provisional and require selection and approval before model fitting."
    scenario_data.to_csv(run / "provisional_pilot_scenarios.csv", index=False)
    env.to_csv(run / "pilot_prediction_features.csv", index=False)
    pd.DataFrame(splits).to_csv(run / "battery_split_plan.csv", index=False)
    write_json(run / "manifest.json", {
        "warning": warning, "definition": definition, "feature_version": FEATURE_VERSION,
        "label_version": LABEL_VERSION, "audit_run": str(audit.relative_to(ROOT)),
        "inputs_sha256": {p.name: sha256(p) for p in [cycle_path, features_path]},
        "scenario_sha256": sha256(run / "provisional_pilot_scenarios.csv"),
        "scenario_counts": {rule: int(size) for rule, size in scenario_data.groupby("Endpoint_Rule").size().items()},
        "primary_complete_by_battery": {b: int(count) for b, count in
                                        env.groupby("Battery_ID").Primary_Features_Available.sum().items()},
    })
    logging.info("Saved %s provisional rows across four scenarios", len(scenario_data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-run", required=True, type=Path)
    args = parser.parse_args()
    run = new_run(OUTPUT)
    initialize_logging(run)
    try:
        build_scenarios(run, args.audit_run.resolve(), json.loads(CONFIG.read_text(encoding="utf-8")))
    except Exception:
        logging.exception("Step 19.42 stopped. Preserve partial outputs for diagnosis.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
