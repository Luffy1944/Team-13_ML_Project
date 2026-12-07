"""Reconstruct the Step 19.36 trace queue from the original MATLAB samples."""

import argparse
import csv
import gzip
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "step19_36_candidate_investigation_priority.xlsx"
EXTRACT = ROOT / "MATLAB_Discharge_Dataset.xlsx"
KEY = ["Battery_ID", "Discharge_Cycle_Number"]
CHANNELS = {
    "Voltage_measured": "V",
    "Current_measured": "A",
    "Temperature_measured": "deg C",
    "Voltage_load": "V",
    "Current_load": "A",
    "Time": "s",
}
CONTEXT = {
    "Previous": "Previous_Observed_Cycle",
    "Current": "Current_Cycle",
    "Next": "Next_Observed_Cycle",
}


def read_discharges(path):
    cycles = loadmat(path, simplify_cells=True)[path.stem]["cycle"]
    if isinstance(cycles, dict):
        cycles = [cycles]
    return {
        number: (index, cycle)
        for number, (index, cycle) in enumerate(
            ((i, c) for i, c in enumerate(cycles, 1)
             if str(c["type"]).strip().lower() == "discharge"), 1
        )
    }


def waveform(data, name):
    return np.asarray(data.get(name, []), dtype=float).reshape(-1)


def mean_finite(values):
    values = values[np.isfinite(values)]
    return float(values.mean()) if values.size else np.nan


def summarize_cycle(battery, ordinal, index, cycle, expected):
    data = cycle["data"]
    arrays = {name: waveform(data, name) for name in CHANNELS}
    time = arrays["Time"]
    time_finite = time.size > 0 and np.isfinite(time).all()
    dt = np.diff(time)
    monotone = time_finite and time.size > 1 and (dt > 0).all()
    duration = time[-1] - time[0] if time.size > 1 else np.nan
    issue_names = []
    if time.size < 2 or not time_finite:
        issue_names.append("missing/short/nonfinite Time")
    if (dt == 0).any() or (dt < 0).any():
        issue_names.append("duplicate/backward Time")
    capacity = waveform(data, "Capacity")
    if capacity.size > 1:
        raise ValueError(f"{battery} discharge {ordinal}: non-scalar Capacity")
    result = {
        "Battery_ID": battery, "Discharge_Cycle_Number": ordinal,
        "MATLAB_Cycle_Index": index, "Source_File": expected.Source_File,
        "MATLAB_Start_Date_Vector": " ".join(map(str, np.asarray(cycle["time"]).reshape(-1))),
        "Ambient_Temperature": float(cycle["ambient_temperature"]),
        "Capacity_Ah": capacity[0] if capacity.size else np.nan,
        "Discharge_Duration_Seconds": duration,
        "Measurement_Count": max(arrays[name].size for name in
                                 ("Voltage_measured", "Current_measured", "Temperature_measured")),
        "Time_Samples": time.size,
        "Median_Positive_Time_Step_s": float(np.median(dt[dt > 0])) if (dt > 0).any() else np.nan,
        "Max_Positive_Time_Step_s": float(dt[dt > 0].max()) if (dt > 0).any() else np.nan,
        "Duplicate_Time_Steps": int((dt == 0).sum()),
        "Backward_Time_Steps": int((dt < 0).sum()),
    }
    sensor_rows = []
    for channel, values in arrays.items():
        finite = values[np.isfinite(values)]
        status = []
        if not values.size:
            status.append("missing/empty")
        if values.size != finite.size:
            status.append("nonfinite samples")
        if channel != "Time" and values.size != time.size:
            status.append("length differs from Time")
        if status:
            issue_names.append(f"{channel}: {', '.join(status)}")
        stats = {}
        for label, stat in (("Mean", np.mean), ("Min", np.min), ("Max", np.max), ("Std", np.std)):
            stats[label] = float(stat(finite)) if finite.size else np.nan
        jumps = np.abs(np.diff(values))
        sensor_rows.append({
            **{name: result[name] for name in KEY}, "Channel": channel,
            "Units": CHANNELS[channel], "Samples": values.size, "Finite_Samples": finite.size,
            "Uses_Elapsed_Time_In_Plot": bool(monotone and values.size == time.size),
            "First": values[0] if values.size else np.nan,
            "Last": values[-1] if values.size else np.nan,
            **stats, "Largest_Adjacent_Change": float(np.nanmax(jumps))
            if np.isfinite(jumps).any() else np.nan,
            "Structural_Notes": "; ".join(status),
        })
        if channel.endswith("_measured"):
            result.update({f"{channel.split('_')[0]}_{label}": value for label, value in stats.items()})
    for prefix in ("Current", "Voltage"):
        result[f"Load_{prefix}_Mean"] = mean_finite(arrays[f"{prefix}_load"])
    result["Structural_Notes"] = "; ".join(issue_names)
    return result, sensor_rows, arrays


def plot_cycles(path, battery, current, roles, data, variables):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), layout="constrained")
    channels = list(CHANNELS)[:-1]
    for ax, channel in zip(axes.flat, channels):
        use_time = all(
            data[ordinal][2][channel].size == data[ordinal][2]["Time"].size
            and bool(data[ordinal][1][channels.index(channel)]["Uses_Elapsed_Time_In_Plot"])
            for ordinal in roles.values()
        )
        for role, ordinal in roles.items():
            result, _, arrays = data[ordinal]
            values = arrays[channel]
            time = arrays["Time"]
            x = time - time[0] if use_time else np.arange(1, values.size + 1)
            ax.plot(x, values, lw=0.9 if role != "Current" else 1.3,
                    label=f"{role} {ordinal} (MATLAB {result['MATLAB_Cycle_Index']})")
        ax.set_title(channel.replace("_", " "))
        ax.set_xlabel("Elapsed time (s)" if use_time else "Sample index")
        ax.set_ylabel(CHANNELS[channel])
        ax.grid(alpha=0.22)
    axes.flat[0].legend(fontsize=8)
    ax = axes.flat[-1]
    ax.axis("off")
    lines = ["Flagged summaries", *[v.replace("_", " ") for v in variables],
             "", "Cycle · Capacity (Ah) · Duration (s)"]
    for role, ordinal in roles.items():
        result = data[ordinal][0]
        lines.append(f"{role} {ordinal} · {result['Capacity_Ah']:.4g} · "
                     f"{result['Discharge_Duration_Seconds']:.4g}")
    ax.text(0, 1, "\n".join(lines), va="top", fontsize=10, transform=ax.transAxes)
    fig.suptitle(f"{battery} discharge {current}")
    fig.savefig(path, dpi=105)
    plt.close(fig)


def require_positive_integer(series, name):
    values = pd.to_numeric(series, errors="raise")
    if values.isna().any() or not (np.isfinite(values) & (values >= 1) & (values % 1 == 0)).all():
        raise ValueError(f"Invalid positive integer in {name}")
    return values.astype(int)


def same_value(left, right):
    return bool(np.isclose(float(left), float(right), rtol=1e-9, atol=1e-9, equal_nan=True))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def investigate(output, make_plots):
    queue = pd.read_excel(QUEUE, sheet_name="Top_200_Trace_Review")
    extracted = pd.read_excel(EXTRACT, sheet_name="Discharge_Data")
    extracted["Discharge_Cycle_Number"] = require_positive_integer(extracted[KEY[1]], KEY[1])
    extracted["MATLAB_Cycle_Index"] = require_positive_integer(
        extracted["MATLAB_Cycle_Index"], "MATLAB_Cycle_Index")
    extract = extracted.set_index(KEY)
    if not extract.index.is_unique:
        raise ValueError("Duplicate battery-cycle keys in discharge extract")
    for column in ["Review_Order", KEY[1], *CONTEXT.values()]:
        queue[column] = require_positive_integer(queue[column], column)
    if (len(queue) != 200 or not queue.Review_Order.is_unique or
            not (queue[KEY[1]] == queue.Current_Cycle).all() or
            not ((queue.Previous_Observed_Cycle < queue.Current_Cycle) &
                 (queue.Current_Cycle < queue.Next_Observed_Cycle)).all()):
        raise ValueError("Unexpected top-200 queue size, duplicate review orders, or cycle context")

    if make_plots:
        (output / "plots").mkdir()
    cases, cycle_rows, sensor_rows, context_rows = [], [], [], []
    input_paths = [Path(__file__).resolve(), QUEUE, EXTRACT]
    input_hashes = [{"Path": str(path.relative_to(ROOT)), "SHA256": sha256(path)} for path in input_paths]
    sample_total = 0
    with gzip.open(output / "samples.csv.gz", "wt", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([*KEY, "MATLAB_Cycle_Index", "Channel", "Sample_Index", "Value"])
        for battery, group in queue.groupby("Battery_ID", sort=True):
            source = ROOT / "Data" / f"{battery}.mat"
            input_hashes.append({"Path": str(source.relative_to(ROOT)), "SHA256": sha256(source)})
            discharges = read_discharges(source)
            expected_ordinals = set(extract.loc[battery].index)
            if expected_ordinals != set(discharges):
                raise ValueError(f"{battery}: worksheet and MATLAB discharge ordinals differ")
            data = {}
            for ordinal in sorted(set(group[list(CONTEXT.values())].to_numpy().ravel())):
                index, cycle = discharges[ordinal]
                expected = extract.loc[battery, ordinal]
                if index != expected.MATLAB_Cycle_Index or source.name != expected.Source_File:
                    raise ValueError(f"{battery} discharge {ordinal}: inconsistent source mapping")
                result, sensors, arrays = summarize_cycle(battery, ordinal, index, cycle, expected)
                mismatches = [c for c in result.keys() & set(expected.index)
                              if c != "Source_File" and not same_value(result[c], expected[c])]
                result["Extract_Mismatched_Fields"] = ", ".join(sorted(mismatches))
                data[ordinal] = (result, sensors, arrays)
                cycle_rows.append(result)
                sensor_rows.extend(sensors)
                for channel, values in arrays.items():
                    writer.writerows((battery, ordinal, index, channel, i, v)
                                     for i, v in enumerate(values, 1))
                    sample_total += values.size

            for current, cycle_group in group.groupby("Current_Cycle", sort=True):
                contexts = cycle_group[list(CONTEXT.values())].drop_duplicates()
                if len(contexts) != 1:
                    raise ValueError(f"{battery} discharge {current}: conflicting queue neighbors")
                roles = {role: int(contexts.iloc[0][column]) for role, column in CONTEXT.items()}
                plot = f"plots/{battery}_discharge_{current:04d}.png" if make_plots else ""
                if plot:
                    plot_cycles(output / plot, battery, current, roles, data, sorted(cycle_group.Variable.unique()))
                for row in cycle_group.to_dict("records"):
                    mismatch = False
                    issues = False
                    for role, ordinal in roles.items():
                        result = data[ordinal][0]
                        raw = result[row["Variable"]]
                        recorded = row[f"{role}_Value"]
                        matches = same_value(raw, recorded)
                        mismatch |= not matches
                        issues |= bool(result["Structural_Notes"])
                        context_rows.append({
                            "Review_Order": row["Review_Order"], "Role": role,
                            **{key: result[key] for key in KEY}, "Variable": row["Variable"],
                            "MATLAB_Cycle_Index": result["MATLAB_Cycle_Index"],
                            "Queue_Value": recorded, "MATLAB_Value": raw,
                            "Difference_MATLAB_Minus_Queue": raw - recorded,
                            "Value_Matches": matches, "Structural_Notes": result["Structural_Notes"],
                            "Capacity_Ah": result["Capacity_Ah"], "Duration_s": result["Discharge_Duration_Seconds"],
                        })
                    cases.append({
                        **row, "Raw_Value_Reconciliation": (
                            "REVIEW_SOURCE_DIFFERENCE" if mismatch else "REPRODUCED"),
                        "Structural_Trace_Check": "CHECK_TRACE_NOTES" if issues else "PASS",
                        "Review_Disposition": "REQUIRES_INTERPRETATION",
                        "Plot": plot,
                    })
            logging.info("%s: %s observations, %s source discharges", battery, len(group), len(data))

    observations = pd.DataFrame(cases).sort_values("Review_Order")
    cycles = pd.DataFrame(cycle_rows)
    channels = pd.DataFrame(sensor_rows)
    context = pd.DataFrame(context_rows).sort_values("Review_Order", kind="stable")
    if len(observations) != len(queue) or not (context.groupby("Review_Order").size() == 3).all():
        raise ValueError("Incomplete observation or neighbor coverage")
    if cycles.duplicated(KEY).any() or sample_total != channels.Samples.sum():
        raise ValueError("Duplicate source cycles or inconsistent sample counts")
    summary = {
        "Queue observations": len(observations),
        "Candidate cycles": len(observations[KEY].drop_duplicates()),
        "Batteries": observations.Battery_ID.nunique(),
        "Unique source cycles including neighbors": len(cycles),
        "Raw channel samples including Time": sample_total,
        "Candidate/context values reproduced": int(context.Value_Matches.sum()),
        "Candidate/context values checked": len(context),
        "Cycles with extraction differences": int(cycles.Extract_Mismatched_Fields.ne("").sum()),
        "Cycles with structural notes": int(cycles.Structural_Notes.ne("").sum()),
        "Plots": int(observations.Plot[observations.Plot.ne("")].nunique()),
    }
    guide = [
        "Queue scope is the saved Step 19.36 Top_200_Trace_Review sheet. Previous and next are its observed neighbors.",
        "MATLAB operation indices and discharge ordinals are 1-based. Samples are 1-based within each channel.",
        "samples.csv.gz stores native signed values by channel with Time as its own channel. Join on sample index only for aligned channels.",
        "Plots use elapsed time where the entire comparison has matching lengths and strictly increasing time. Otherwise the axis is sample index.",
        "Matching values verify extraction and indexing. Sensor accuracy and operational explanations require separate evidence.",
        "Structural checks flag missing, nonfinite, length-mismatched, duplicate-time, and backward-time data. They cannot detect every waveform anomaly.",
        "No reviewer decisions, EOL events, labels, or data corrections are produced by this check.",
    ]
    inputs = pd.DataFrame(input_hashes)
    with pd.ExcelWriter(output / "trace_investigation.xlsx", engine="openpyxl") as excel:
        for name, frame in (
            ("Summary", pd.DataFrame(summary.items(), columns=["Metric", "Value"])),
            ("Observations", observations), ("Neighbor_Comparison", context),
            ("Source_Cycles", cycles), ("Channel_Diagnostics", channels),
            ("Input_Hashes", inputs), ("Methods", pd.DataFrame({"Method": guide})),
        ):
            frame.to_excel(excel, sheet_name=name, index=False)
            excel.sheets[name].freeze_panes = "A2"
            excel.sheets[name].auto_filter.ref = excel.sheets[name].dimensions
    for name, count in summary.items():
        logging.info("%s: %s", name, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-plots", action="store_true", help="Skip PNG output")
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = ROOT / "results" / "step19_38_sensor_trace_investigation" / run_id
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", handlers=[
        logging.FileHandler(output / "run.log", encoding="utf-8"), logging.StreamHandler(),
    ])
    logging.info("Output directory: %s", output)
    try:
        investigate(output, not args.no_plots)
    except Exception:
        logging.exception("Step 19.38 failed. This run may contain partial outputs.")
        return 1
    logging.info("Step 19.38 complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
