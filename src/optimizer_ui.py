"""Streamlit controls for the fresh-batch optimizer experiment backend."""
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import streamlit as st

from . import optimizer_experiments as backend
from .optimizers import OptimizerConfig

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/optimizers"
PILOT = ROOT / "results/optimizer_pilot"
ALGORITHMS = {"SGD": "sgd", "Momentum SGD": "momentum", "Exact polar": "polar",
              "Polynomial Muon": "muon"}
METRICS = {"Population risk": "population_risk", "Risk minus floor": "gap_to_floor",
           "Scalar bias": "bias", "Signed bias mismatch": "bias_mismatch", "Elapsed seconds": "elapsed_seconds"}
BUNDLE_FILES = ("config.json", "resolved_config.json", "metadata.json", "trajectories.csv",
                "summary.csv", "runs.csv", "paired_endpoints.csv")
PARAMETERS = {"lr": "Matrix learning rate", "bias_lr": "Bias learning rate",
              "batch_size": "Mini-batch size", "weight_decay": "Matrix weight decay",
              "momentum": "Momentum coefficient", "ns_steps": "Polynomial iterations"}


def read_bundle(path):
    meta = json.loads((path / "metadata.json").read_bytes())
    if meta.get("schema") != "optimizer-explorer-v1" or meta.get("status") != "complete":
        raise ValueError("Choose a completed optimizer experiment")
    files = {name: (path / name).read_bytes() for name in BUNDLE_FILES}
    tables = {name: pd.read_csv(BytesIO(files[f"{name}.csv"]), dtype={"label": str, "baseline": str},
                                keep_default_na=False, na_values=[""])
              for name in ("summary", "runs", "paired_endpoints")}
    return dict(path=path, files=files, config=json.loads(files["resolved_config.json"]),
                floor=meta["rank_floor"], **tables)


def adopt(path):
    loaded = read_bundle(path)
    st.session_state.ox_run = loaded
    st.session_state.ox_archive = None


def reopen():
    with st.sidebar.expander("Open an optimizer run"):
        choices = {}
        for root in (RESULTS, PILOT):
            for meta in sorted(root.glob("*/metadata.json"), reverse=True):
                choices[f"{root.name}/{meta.parent.name}"] = meta.parent
        if choices:
            selected = st.selectbox("Saved experiment", choices.keys(), key="ox_saved")
            if st.button("Open saved results", key="ox_open"):
                try:
                    adopt(choices[selected])
                except (OSError, ValueError, KeyError) as exc:
                    st.error(f"Could not open this experiment: {exc}")
        else:
            st.caption("Saved optimizer experiments appear here.")


def model_controls():
    with st.sidebar:
        st.header("Teacher and student")
        a, b = st.columns(2)
        model = dict(alpha=a.number_input("Teacher decay α", 0., value=.35, key="ox_alpha"),
                     beta=b.number_input("Covariance decay β", 0., value=.35, key="ox_beta"),
                     d=st.number_input("Dimension d", 1, value=16, key="ox_d"))
        a, b = st.columns(2)
        model["r"] = a.number_input("Teacher rank", 1, value=8, key="ox_r")
        model["rs"] = b.number_input("Student width", 1, value=4, key="ox_rs")
        model["replicates"] = st.number_input("Paired replicates", 1, value=4, key="ox_reps")
        with st.expander("Initialization and sampling"):
            model["seed"] = st.number_input("Initialization seed", 0, value=20261118, key="ox_seed")
            init = st.selectbox("Initial weight scale", ["Paper", "Custom"], key="ox_init")
            model["initialization_std"] = ("paper" if init == "Paper" else
                st.number_input("Initial Gaussian standard deviation", 1e-10, value=.1, format="%.6g", key="ox_std"))
            model["bias_initialization"] = st.selectbox("Initial bias", ["normal", "zero"], key="ox_bias_init")
            data_seed = st.number_input("Data seed", 0, value=90210, key="ox_data_seed")
            noise = st.number_input("Observation noise standard deviation", 0., value=0., key="ox_noise")
    return dict(model=model, data_seed=data_seed, noise_std=noise)


def optimizer_controls(label, expanded):
    algorithm = ALGORITHMS[label]
    prefix = f"ox_{algorithm}_"
    with st.expander(label, expanded=expanded):
        defaults = OptimizerConfig(algorithm=algorithm).to_dict()
        defaults["lr"] = {"sgd": .04, "momentum": .01, "polar": .02, "muon": .02}[algorithm]
        if algorithm == "muon":
            preset = st.selectbox("Starting settings", ["Controlled comparison", "PyTorch matrix + auxiliary Adam"],
                                  key=prefix+"preset")
            if preset != "Controlled comparison":
                defaults = OptimizerConfig.reference_preset().to_dict()
                prefix += "reference_"
            else:
                prefix += "controlled_"
        entry = dict(label=label, algorithm=algorithm)
        a, b, c = st.columns(3)
        entry["lr"] = a.number_input("Matrix learning rate", 0., value=defaults["lr"], format="%.6g", step=.001,
                                     key=prefix+"lr", help="Multiplier of the selected matrix update direction.")
        entry["batch_size"] = b.number_input("Mini-batch size", 1, value=32, key=prefix+"batch_size")
        entry["weight_decay"] = c.number_input("Matrix weight decay", 0., value=defaults["weight_decay"],
                                               format="%.6g", key=prefix+"weight_decay")
        if algorithm != "sgd":
            a, b = st.columns(2)
            entry["momentum"] = a.number_input("Momentum coefficient", 0., value=defaults["momentum"],
                                               key=prefix+"momentum", format="%.6g")
            entry["nesterov"] = b.checkbox("Nesterov momentum", value=True, key=prefix+"nesterov")
        if algorithm in ("polar", "muon"):
            entry["shape_scale"] = st.selectbox("Matrix shape scaling", ["original", "none", "rms"],
                                                key=prefix+"shape_scale",
                                                help="original: √max(1,d/rs). rms: 0.2√max(d,rs). none: unit multiplier.")
        if algorithm == "muon":
            a, b = st.columns(2)
            entry["ns_steps"] = a.number_input("Polynomial iterations", 1, 99, value=5, key=prefix+"ns_steps")
            precision = ["float64", "torch_bf16"]
            entry["precision"] = b.selectbox("Polynomial arithmetic", precision, index=precision.index(defaults["precision"]),
                                             key=prefix+"precision", help="BF16 uses the pinned optional PyTorch dependency.")
        a, b = st.columns(2)
        entry["bias_rule"] = a.selectbox("Scalar bias update", ["sgd", "adam"],
                                         index=int(defaults["bias_rule"] == "adam"), key=prefix+"bias_rule")
        entry["bias_lr"] = b.number_input("Bias learning rate", 0., value=defaults["bias_lr"], format="%.6g",
                                         step=.001, key=prefix+"bias_lr")
    return entry


def sweep(entry):
    options = [field for field in PARAMETERS if field in entry]
    field = st.selectbox("Sweep parameter", options, format_func=PARAMETERS.get, key="ox_sweep_field")
    start = entry[field]
    suggestions = [start, max(1, start*2)] if field in ("batch_size", "ns_steps") else [start/2, start]
    if suggestions[0] == suggestions[1]:
        suggestions = [0, .01]
    text = st.text_input("Sweep values (comma-separated)", ", ".join(f"{v:g}" for v in suggestions),
                         key=f"ox_values_{entry['algorithm']}_{field}")
    convert = int if field in ("batch_size", "ns_steps") else float
    try:
        values = [convert(token.strip()) for token in text.split(",")]
    except ValueError as exc:
        raise ValueError(f"Enter comma-separated {convert.__name__} values for {PARAMETERS[field]}") from exc
    if len(values) != len(set(values)) or not all(np.isfinite(x) for x in values):
        raise ValueError("Sweep values must be distinct and finite")
    return [{**entry, field: v, "label": f"{entry['label']} · {field}={v}"} for v in values]


def plot_results(run, metric, axis, intervals, show_floor):
    fig = Figure(figsize=(8, 4.3), layout="constrained")
    ax = fig.subplots()
    for label, group in run["summary"].groupby("label", sort=False):
        x = group[axis].to_numpy()
        line, = ax.plot(x, group[metric+"_mean"], label=label, lw=1.8)
        if intervals:
            ax.fill_between(x, group[metric+"_low"], group[metric+"_high"], color=line.get_color(), alpha=.16)
    if show_floor and metric in ("population_risk", "gap_to_floor"):
        ax.axhline(run["floor"] if metric == "population_risk" else 0., color=".35", ls=":", label="Rank floor")
    ax.set(xlabel="Optimizer steps" if axis == "step" else "Fresh samples processed",
           ylabel=next(name for name, value in METRICS.items() if value == metric))
    ax.grid(alpha=.18)
    ax.legend(fontsize=8)
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def show_results(draft):
    run = st.session_state.get("ox_run")
    if run is None:
        return
    st.header("Results")
    st.caption(str(run["path"]))
    if draft != run["config"]:
        st.info("Current controls differ from the displayed experiment.")
    a, b = st.columns(2)
    available = [name for name, field in METRICS.items() if field+"_mean" in run["summary"]]
    metric = METRICS[a.selectbox("Quantity", available, key="ox_metric")]
    axes = {"Optimizer steps": "step", "Samples processed": "samples"}
    axis_name = b.radio("Horizontal axis", axes.keys(), index=int(run["config"]["protocol"] == "samples"),
                        horizontal=True, key="ox_axis_"+run["config"]["protocol"])
    a, b = st.columns(2)
    intervals = a.checkbox("Show 95% intervals", value=True, key="ox_ci")
    floor = b.checkbox("Show rank floor", value=True, key="ox_floor",
                       disabled=metric not in ("population_risk", "gap_to_floor"))
    png = plot_results(run, metric, axes[axis_name], intervals, floor)
    st.image(png)
    st.download_button("Download displayed figure", png, f"{metric}_{axes[axis_name]}.png",
                       "image/png", key="ox_png", on_click="ignore")
    st.caption("Means and pointwise 95% t intervals use paired initializations and data streams. "
               "Missing replicates suppress the cohort mean. One replicate has no interval. "
               "Runtime includes sampling, updates and exact risk evaluation.")
    outcomes = run["runs"].groupby(["label", "status"], sort=False).size().unstack(fill_value=0)
    st.subheader("Trajectory outcomes")
    st.dataframe(outcomes, width="stretch")
    st.caption("Exploding finite means peak risk exceeded 10 × max(1, initial risk) during this run. "
               "Nonfinite and numerical failures retain their recorded step and reason.")
    if (run["runs"].status != "bounded_finite").any():
        affected = run["runs"][run["runs"].status != "bounded_finite"]
        st.dataframe(affected[["label", "replicate", "status", "peak_risk", "first_crossing_step",
                               "failure_step", "error"]], hide_index=True, width="stretch")
    with st.expander("Endpoint statistics and paired differences"):
        endpoints = run["summary"].groupby("label", sort=False).tail(1)
        st.dataframe(endpoints, hide_index=True, width="stretch")
        if not run["paired_endpoints"].empty:
            st.caption("Endpoint contrasts are label minus baseline within each replicate.")
            st.dataframe(run["paired_endpoints"], hide_index=True, width="stretch")
    with st.expander("Configuration and downloads"):
        st.json(run["config"], expanded=False)
        name = st.selectbox("Result file", BUNDLE_FILES, key="ox_artifact")
        st.download_button(f"Download {name}", run["files"][name], name,
                           "application/json" if name.endswith(".json") else "text/csv",
                           key="ox_file", on_click="ignore")
        if st.session_state.get("ox_archive") is None and st.button("Prepare run ZIP", key="ox_prepare"):
            buf = BytesIO()
            with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
                for filename, data in run["files"].items():
                    archive.writestr(filename, data)
            st.session_state.ox_archive = buf.getvalue()
        if st.session_state.get("ox_archive") is not None:
            st.download_button("Download run ZIP", st.session_state.ox_archive, run["path"].name+".zip",
                               "application/zip", key="ox_zip", on_click="ignore")


def explorer():
    st.title("Optimizer Explorer")
    common = model_controls()
    reopen()
    common["study_id"] = st.text_input("Experiment name", "optimizer_exploration", key="ox_study")
    mode = st.radio("Experiment mode", ["Single optimizer", "Compare optimizers", "Parameter sweep"],
                    horizontal=True, key="ox_mode")
    if mode == "Compare optimizers":
        selected = st.multiselect("Optimizers", list(ALGORITHMS), default=list(ALGORITHMS), key="ox_multiple")
    else:
        selected = [st.selectbox("Optimizer", list(ALGORITHMS), key="ox_single")]
    a, b, c = st.columns(3)
    protocol = a.radio("Training budget", ["Fixed steps", "Fixed samples"], key="ox_protocol")
    common["protocol"] = "steps" if protocol == "Fixed steps" else "samples"
    common["budget"] = b.number_input("Steps per run" if protocol == "Fixed steps" else "Samples per run", 1,
                                      value=64 if protocol == "Fixed steps" else 2048,
                                      key="ox_budget_"+common["protocol"])
    common["save_every"] = c.number_input("Save every k steps", 1, value=4, key="ox_save")
    entries = [optimizer_controls(label, expanded=mode != "Compare optimizers") for label in selected]
    resolved = None
    try:
        if mode == "Parameter sweep":
            entries = sweep(entries[0])
        resolved = backend.validate({**common, "optimizers": entries})
    except ValueError as exc:
        st.error(str(exc))
    allowed = resolved is not None
    if resolved:
        settings = pd.DataFrame(entries)
        settings["steps"] = [backend.planned_steps(resolved, n) for n in settings.batch_size]
        settings["samples"] = settings.steps * settings.batch_size
        trajectories = len(entries)*resolved["model"]["replicates"]
        st.caption(f"{trajectories} trajectories across {len(entries)} settings")
        st.dataframe(settings, hide_index=True, width="stretch")
        total_steps = sum(int(k) for k in settings.steps) * resolved["model"]["replicates"]
        if trajectories > 32 or total_steps > 20000 or resolved["model"]["d"] > 128 or settings.batch_size.max() > 512:
            st.warning("This workload may take longer than the validated pilot.")
    if st.button("Run optimizer experiment", disabled=not allowed, type="primary", key="ox_run_button"):
        try:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            with st.spinner("Running paired trajectories…"):
                path = backend.run_experiment({**common, "optimizers": entries},
                                              RESULTS/f"{resolved['study_id']}-{stamp}")
                adopt(path)
        except (ValueError, OSError, RuntimeError, ArithmeticError) as exc:
            st.error(f"Experiment could not complete: {exc}")
    show_results(resolved)
