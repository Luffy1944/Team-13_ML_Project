"""Replay source extraction and assess a separate end-of-discharge pilot feature set."""

import json
import logging
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
from zlib import crc32

import numpy as np
import pandas as pd

from step19_38_sensor_trace_investigation import (
    EXTRACT, KEY, ROOT, read_discharges, sha256, summarize_cycle, waveform,
)

RESULTS = ROOT / "results" / "step19_41_data_and_features"
FEATURE_VERSION = "19.41-pilot"
PRIMARY = ["Duration_s", "Time_Weighted_Measured_Voltage_V"]
EXPANDED = [*PRIMARY, "Time_Weighted_Temperature_Rise_C"]


def new_run(base):
    run = base / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run.mkdir(parents=True)
    return run


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def initialize_logging(run):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(run / "run.log", encoding="utf-8"),
    ])
    logging.info("Output directory %s", run)


def eligible_time(time):
    return time.size > 1 and np.isfinite(time).all() and (np.diff(time) > 0).all()


def weighted_mean(time, signal):
    if signal.size != time.size or not np.isfinite(signal).all():
        return np.nan
    return float(np.trapezoid(signal, x=time) / (time[-1] - time[0]))


def cycle_features(raw):
    time = waveform(raw, "Time")
    if not eligible_time(time):
        return dict.fromkeys(EXPANDED, np.nan)
    voltage = waveform(raw, "Voltage_measured")
    temperature = waveform(raw, "Temperature_measured")
    return {
        "Duration_s": float(time[-1] - time[0]),
        "Time_Weighted_Measured_Voltage_V": weighted_mean(time, voltage),
        "Time_Weighted_Temperature_Rise_C": (
            weighted_mean(time, temperature - temperature[0]) if temperature.size else np.nan
        ),
    }


def same(left, right):
    return np.isclose(left, right, rtol=1e-9, atol=1e-9, equal_nan=True)


def archive_check():
    folder = ROOT / "Data"
    with ZipFile(ROOT / "Data.zip") as archive:
        entries = {e.filename: e for e in archive.infolist() if not e.is_dir()}
    disk = {p.relative_to(ROOT).as_posix() for p in folder.iterdir() if p.is_file()}
    if set(entries) != disk:
        raise ValueError("Archive and extracted source coverage differ")
    for name, entry in entries.items():
        content = (ROOT / name).read_bytes()
        if len(content) != entry.file_size or crc32(content) != entry.CRC:
            raise ValueError(f"Archive and extracted bytes differ for {name}")
    return len(entries)


def feature_register(frozen_names):
    prefix_notes = {
        "Voltage": ("Voltage_measured", "V", "Terminal voltage", "Discharge cutoff and sample placement"),
        "Current": ("Current_measured", "A", "Signed battery current", "Load level and sample placement"),
        "Temperature": ("Temperature_measured", "deg C", "Cell temperature", "Thermal conditions and sample placement"),
    }
    stats = {"Mean": "Arithmetic mean", "Min": "Minimum", "Max": "Maximum", "Std": "Population standard deviation"}
    entries = {}
    for prefix, (field, unit, meaning, sensitivity) in prefix_notes.items():
        for suffix, definition in stats.items():
            entries[f"{prefix}_{suffix}"] = (field, unit, meaning, definition, "End of discharge",
                "Use finite samples; empty result is missing", sensitivity, "Can encode protocol or acquisition phase",
                "Revise as time-weighted voltage" if prefix == "Voltage" and suffix == "Mean"
                else "Diagnostic for the pilot")
    entries.update({
        "Ambient_Temperature": ("ambient_temperature", "deg C", "Ambient temperature", "Cycle metadata scalar",
            "Timestamp unverified", "Missing stays missing", "Temperature protocol", "Timing and cohort identity",
            "Eligibility context only for the archived cohort"),
        "Discharge_Duration_Seconds": ("Time", "s", "Observed discharge duration", "Last minus first elapsed time",
            "End of discharge", "Missing if fewer than two timestamps", "Load, cutoff, or shortened record",
            "Cutoff and protocol proxy", "Retain with strictly increasing finite time"),
        "Load_Current_Mean": ("Current_load", "A", "Signed load-current level", "Arithmetic mean",
            "End of discharge", "Use finite samples; empty result is missing", "Sign convention and cadence",
            "Observed recording phase and possible cycle age proxy", "Omit from candidate model inputs"),
        "Load_Voltage_Mean": ("Voltage_load", "V", "Mean load voltage", "Arithmetic mean",
            "End of discharge", "Use finite samples; empty result is missing", "Load protocol and cadence",
            "Can encode protocol or acquisition phase", "Diagnostic for the pilot"),
        "Measurement_Count": ("Voltage_measured, Current_measured, Temperature_measured", "samples", "Sampling coverage",
            "Maximum of the three raw array lengths", "End of discharge", "Empty arrays contribute zero",
            "Cadence, duration, data acquisition", "Observed recording phase and possible cycle age proxy",
            "Omit from candidate model inputs"),
    })
    return pd.DataFrame([
        [name, *entries[name]] for name in frozen_names
    ], columns=["Feature", "MATLAB_Source", "Units", "Physical_Meaning", "Definition", "Available_At",
                "Missing_Data", "Protocol_Sensitivity", "Leakage_Or_Transfer_Risk", "Pilot_Disposition"])


def run_audit(run):
    archive_count = archive_check()
    master_file = ROOT / "Battery_RUL_Complete_Dataset.xlsx"
    freeze_file = ROOT / "step19_19_feature_set_freeze.xlsx"
    prepared_file = ROOT / "step19_1_rul_dataset_preparation.xlsx"
    eligible_file = ROOT / "step19_16_baseline_eligibility_audit.xlsx"
    prior = pd.read_excel(EXTRACT, "Discharge_Data").set_index(KEY)
    master = pd.read_excel(master_file, "Battery_Data")
    master = master[master.Cycle_Type.str.lower().eq("discharge")].set_index(KEY)
    frozen = pd.read_excel(freeze_file, "Frozen_Feature_Data").set_index(KEY)
    prepared = pd.read_excel(prepared_file, "Model_Feature_Data").set_index(KEY)
    eligible = pd.read_excel(eligible_file, "Eligible_Records").rename(columns={"Prediction_Cycle": KEY[1]}).set_index(KEY)
    if not all(t.index.is_unique for t in (prior, master, frozen, prepared, eligible)):
        raise ValueError("Duplicate battery-cycle identifiers in an existing workbook")
    if set(frozen.index) != set(eligible.index) or not (eligible.index.get_level_values(1) >
                                                       eligible.Latest_Baseline_Source_Cycle).all():
        raise ValueError("Existing baseline eligibility differs from the frozen row set")

    paths = sorted((ROOT / "Data").glob("*.mat"))
    rows, diagnostics, candidate, cadence, prefix_checks = [], [], [], [], 0
    for path in paths:
        battery = path.stem
        discharges = read_discharges(path)
        if not discharges or set(discharges) != set(range(1, len(discharges) + 1)):
            raise ValueError(f"{battery}: missing or noncontiguous source discharge ordinals")
        for ordinal, (index, discharge) in discharges.items():
            cycle, channel_rows, arrays = summarize_cycle(
                battery, ordinal, index, discharge, SimpleNamespace(Source_File=path.name))
            rows.append(cycle)
            diagnostics.extend(channel_rows)
            key = {name: cycle[name] for name in KEY}
            raw = discharge["data"]
            revised = cycle_features(raw)
            candidate.append({**key, **revised})

            # Evaluate a fixed within-cycle decimation on the same trace at two phases.
            t = arrays["Time"]
            if not eligible_time(t):
                continue
            changes = {}
            for phase in (0, 1):
                keep = np.unique(np.r_[0, np.arange(phase, t.size, 2), t.size - 1])
                reduced = {name: values[keep] for name, values in arrays.items() if values.size == t.size}
                decimated = cycle_features(reduced)
                for name in EXPANDED:
                    changes[f"{name}_Phase{phase}_Change"] = decimated[name] - revised[name]
                voltage = arrays["Voltage_measured"]
                if voltage.size == t.size and np.isfinite(voltage).all():
                    changes[f"Voltage_Mean_Phase{phase}_Change"] = float(voltage[keep].mean() - voltage.mean())
            cadence.append({**key, **changes})
        # Re-extract the input prefix and compare its features with the full-life pass.
        prefix = min(len(discharges), 10)
        for row in candidate[-len(discharges):][:prefix]:
            check = cycle_features(discharges[row[KEY[1]]][1]["data"])
            if not all(same(row[name], check[name]) for name in EXPANDED):
                raise ValueError(f"{battery}: features differ in a prefix replay")
            prefix_checks += 1
        logging.info("Replayed %s discharge records for %s", len(discharges), battery)

    raw = pd.DataFrame(rows).set_index(KEY)
    features = pd.DataFrame(candidate).set_index(KEY)
    if not raw.index.is_unique or set(raw.index) != set(prior.index) or set(raw.index) != set(master.index):
        raise ValueError("Source, master and discharge workbook keys differ")
    common = prior.columns.intersection(raw.columns).difference(["Source_File"])
    mismatch = ~same(raw[common], prior.loc[raw.index, common])
    changes = pd.DataFrame(mismatch, index=raw.index, columns=common).stack()
    differences = changes[changes].reset_index(name="Discharge_Export_Difference")
    master_aligned = master.loc[raw.index]
    master_diff = (~same(raw.Capacity_Ah, master_aligned.Capacity_Ah) |
                   ~same(raw.MATLAB_Cycle_Index, master_aligned.Cycle_Number) |
                   raw.Source_File.ne(master_aligned.Source_File))
    frozen_diff = ~same(frozen, raw.loc[frozen.index, frozen.columns])
    positive = np.isfinite(raw.Capacity_Ah) & raw.Capacity_Ah.gt(0)
    if (mismatch.any() or raw.Source_File.ne(prior.loc[raw.index].Source_File).any() or
            master_diff.any() or frozen_diff.any() or set(raw.index[positive]) != set(prepared.index)):
        differences.to_csv(run / "extraction_differences.csv", index=False)
        raw.loc[master_diff].to_csv(run / "master_differences.csv")
        pd.DataFrame(frozen_diff, index=frozen.index, columns=frozen.columns).to_csv(run / "frozen_differences.csv")
        raise ValueError("One or more comparisons with the existing dataset failed")

    channels = pd.DataFrame(diagnostics)
    evidence = raw.assign(Positive_Capacity=positive, In_Prepared=raw.index.isin(prepared.index),
                          In_Frozen=raw.index.isin(frozen.index))
    evidence.to_csv(run / "verified_discharge_cycles.csv")
    channels.to_csv(run / "channel_quality.csv", index=False)
    features.to_csv(run / "candidate_features.csv")
    pd.DataFrame(cadence).to_csv(run / "cadence_sensitivity.csv", index=False)
    feature_register(frozen.columns).to_csv(run / "frozen_feature_decisions.csv", index=False)
    raw[frozen.columns].groupby(level=0).agg(["count", "min", "median", "max", "std"]).to_csv(
        run / "within_battery_feature_variability.csv")
    raw[raw.Structural_Notes.ne("")].to_csv(run / "cycles_with_structural_notes.csv")
    summary = {
        "batteries": len(paths), "archive_files_reconciled": archive_count,
        "source_discharges": len(raw), "master_discharge_key_capacity_operation_mismatches": int(master_diff.sum()),
        "extraction_numeric_mismatches": int(mismatch.sum()),
        "missing_capacity": int(raw.Capacity_Ah.isna().sum()),
        "nonpositive_capacity": int(raw.Capacity_Ah.le(0).sum()),
        "prepared_positive_capacity_rows": len(prepared), "frozen_rows": len(frozen),
        "frozen_batteries": int(frozen.index.get_level_values(0).nunique()),
        "frozen_feature_value_mismatches": int(frozen_diff.sum()),
        "cycles_with_structural_notes": int(raw.Structural_Notes.ne("").sum()),
        "duplicate_or_backward_time_cycles": int((raw.Duplicate_Time_Steps + raw.Backward_Time_Steps).gt(0).sum()),
        "primary_features_complete": int(features[PRIMARY].notna().all(axis=1).sum()),
        "expanded_features_complete": int(features[EXPANDED].notna().all(axis=1).sum()),
        "prefix_rows_replayed": prefix_checks, "feature_version": FEATURE_VERSION,
    }
    write_json(run / "summary.json", summary)
    write_json(run / "environment.json", {
        "python": platform.python_version(),
        **{pkg: version(pkg) for pkg in ("numpy", "pandas", "scipy", "openpyxl", "matplotlib", "scikit-learn", "joblib")},
    })
    sources = [Path(__file__), Path(__file__).with_name("step19_38_sensor_trace_investigation.py"),
               ROOT / "Data.zip", EXTRACT, master_file, freeze_file, prepared_file, eligible_file, *paths]
    pd.DataFrame([{"Path": str(path.resolve().relative_to(ROOT)), "SHA256": sha256(path)}
                  for path in sources]).to_csv(run / "input_hashes.csv", index=False)
    logging.info("Validated data and feature replay %s", summary)


def main():
    run = new_run(RESULTS)
    initialize_logging(run)
    try:
        run_audit(run)
    except Exception:
        logging.exception("Step 19.41 stopped. Preserve partial outputs for diagnosis.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
