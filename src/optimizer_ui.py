"""Streamlit controls for the fresh-batch optimizer experiment backend."""
from datetime import datetime, timezone
from io import BytesIO
import json
from pathlib import Path
from textwrap import fill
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
CENTERING_PILOT = ROOT / "results/optimizer_centering_study"
GF_DEMO = ROOT / "results/optimizer_gf_reference"
ALGORITHMS = {"SGD": "sgd", "Momentum SGD": "momentum", "Exact polar": "polar",
              "Polynomial Muon": "muon"}
MODES = {"trainable_bias": "Trainable Bias", "exact_centering": "Exact Centering",
         "oracle_recentered": "Oracle Recentered (advanced diagnostic)"}
INITIALIZATIONS = {"normal": "Random normal", "balanced": "Population-centering value", "zero": "Zero"}
CENTERING_ARMS = {"Trainable Bias · random normal": ("trainable_bias", "normal"),
                  "Trainable Bias · balanced": ("trainable_bias", "balanced"),
                  "Exact Centering": ("exact_centering", None),
                  "Oracle Recentered (advanced diagnostic)": ("oracle_recentered", None),
                  "Trainable Bias · zero": ("trainable_bias", "zero")}
METRICS = {"Population risk": "population_risk", "Risk minus floor": "gap_to_floor",
           "Feature risk": "feature_risk", "Bias risk (½ mismatch²)": "bias_risk",
           "Scalar bias": "bias", "Signed bias mismatch": "bias_mismatch", "Elapsed seconds": "elapsed_seconds"}
BUNDLE_FILES = ("config.json", "resolved_config.json", "metadata.json", "trajectories.csv",
                "summary.csv", "runs.csv", "paired_endpoints.csv")
GF_FILES = ("gf_runs.csv", "gf_trajectories.csv", "gf_summary.csv")
GF_METRICS = ("population_risk", "feature_risk", "gap_to_floor")
PARAMETERS = {"lr": "Matrix learning rate", "bias_lr": "Bias learning rate",
              "batch_size": "Mini-batch size", "weight_decay": "Matrix weight decay",
              "momentum": "Momentum coefficient", "ns_steps": "Polynomial iterations"}


def read_bundle(path):
    meta = json.loads((path / "metadata.json").read_bytes())
    if meta.get("schema") != "optimizer-explorer-v1" or meta.get("status") != "complete":
        raise ValueError("Choose a completed optimizer experiment")
    files = {name: (path / name).read_bytes() for name in BUNDLE_FILES}
    config = json.loads(files["resolved_config.json"])
    table_names = ["summary", "runs", "paired_endpoints"]
    warning = None
    if config.get("gf_reference", {}).get("enabled"):
        missing = [name for name in GF_FILES if not (path/name).is_file()]
        if missing:
            warning = "Population GF results are incomplete. Missing " + ", ".join(missing) + "."
        else:
            files.update({name: (path/name).read_bytes() for name in GF_FILES})
            table_names.extend(("gf_summary", "gf_runs"))
    tables = {name: pd.read_csv(BytesIO(files[f"{name}.csv"]), dtype={"label": str, "baseline": str},
                                keep_default_na=False, na_values=[""])
              for name in table_names}
    return dict(path=path, files=files, config=config, gf_warning=warning, floor=meta["rank_floor"], **tables)


def adopt(path):
    loaded = read_bundle(path)
    st.session_state.ox_run = loaded
    st.session_state.ox_archive = None


def reopen():
    with st.sidebar.expander("Open an optimizer run"):
        choices = {}
        for root in (RESULTS, PILOT, CENTERING_PILOT, GF_DEMO):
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


def model_controls(compare_centering):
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
        if not compare_centering:
            model["centering_mode"] = st.selectbox("Centering mode", list(MODES), format_func=MODES.get,
                                                    key="ox_centering")
        with st.expander("Initialization and sampling"):
            model["seed"] = st.number_input("Initialization seed", 0, value=20261118, key="ox_seed")
            init = st.selectbox("Initial weight scale", ["Paper", "Custom"], key="ox_init")
            model["initialization_std"] = ("paper" if init == "Paper" else
                st.number_input("Initial Gaussian standard deviation", 1e-10, value=.1, format="%.6g", key="ox_std"))
            if model.get("centering_mode") == "trainable_bias":
                model["bias_initialization"] = st.selectbox("Initial bias", list(INITIALIZATIONS),
                    format_func=INITIALIZATIONS.get, key="ox_bias_init",
                    help="Balanced initialization sets b₀ to the population mean at W₀. The scalar then trains normally.")
            data_seed = st.number_input("Data seed", 0, value=90210, key="ox_data_seed")
            noise = st.number_input("Observation noise standard deviation", 0., value=0., key="ox_noise")
    return dict(model=model, data_seed=data_seed, noise_std=noise)


def optimizer_controls(label, expanded, trains_bias):
    algorithm = ALGORITHMS[label]
    prefix = f"ox_{algorithm}_"
    with st.expander(label, expanded=expanded):
        defaults = OptimizerConfig(algorithm=algorithm).to_dict()
        defaults["lr"] = {"sgd": .04, "momentum": .01, "polar": .02, "muon": .02}[algorithm]
        if algorithm == "muon":
            reference = "PyTorch matrix + auxiliary Adam" if trains_bias else "PyTorch matrix settings"
            preset = st.selectbox("Starting settings", ["Controlled comparison", reference],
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
        if trains_bias:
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


def compare_centering_entries(entry, arms, rate_text):
    if len(arms) < 2:
        raise ValueError("Select at least two centering conditions to compare.")
    if rate_text.strip():
        try:
            rates = [float(token.strip()) for token in rate_text.split(",")]
        except ValueError as exc:
            raise ValueError("Enter comma-separated matrix learning rates.") from exc
    else:
        rates = [entry["lr"]]
    if len(set(rates)) != len(rates) or not all(np.isfinite(r) and r >= 0 for r in rates):
        raise ValueError("Matrix learning rates must be distinct, finite and nonnegative.")
    conditions = []
    for arm in arms:
        mode, initialization = CENTERING_ARMS[arm]
        settings = {**entry, "centering_mode": mode}
        if initialization is None:
            settings.pop("bias_rule", None)
            settings.pop("bias_lr", None)
        else:
            settings["bias_initialization"] = initialization
        for rate in rates:
            label = f"{entry['label']} · {arm}"
            if len(rates) > 1:
                label += f" · η={rate}"
            conditions.append({**settings, "lr": rate, "label": label})
    return conditions


def effective_mode(config, entry):
    return entry.get("centering_mode", config["model"].get("centering_mode", "trainable_bias"))


def gf_controls():
    with st.sidebar.expander("Population GF reference"):
        if not st.checkbox("Compute matched population GF", key="ox_compute_gf",
                           help="Adds a deterministic population solution for each paired initialization when you run."):
            return {}
        st.caption("Ordinary SGD uses t = kη/rₛ with a positive matrix rate, zero weight decay and SGD for a "
                   "trainable scalar. Other settings use the independent GF time grid below. "
                   "Exact Centering and Oracle Recentered share a weight-only flow.")
        defaults = backend.GF_DEFAULTS
        options = dict(enabled=True)
        a, b = st.columns(2)
        options["time_max"] = a.number_input("Independent GF end time", 0., value=defaults["time_max"], key="ox_gf_end")
        options["points"] = b.number_input("Independent GF points", 2, value=defaults["points"], key="ox_gf_points")
        options["delta"] = st.number_input("Independent joint GF timescale δ", 0., value=defaults["delta"],
            format="%.6g", key="ox_gf_delta", help="Only the independent joint reference uses this timescale.")
        a, b = st.columns(2)
        options["rtol"] = a.number_input("GF relative tolerance", 0., value=defaults["rtol"], step=1e-9,
                                         format="%.2e", key="ox_gf_rtol")
        options["atol"] = b.number_input("GF absolute tolerance", 0., value=defaults["atol"], step=1e-11,
                                         format="%.2e", key="ox_gf_atol")
        return options


def gf_plot_groups(run, axis):
    """Combine curves only if their replicate-level solves and plotted grids match."""
    groups = {}
    identities = run["gf_runs"].sort_values("replicate").groupby("label", sort=False)
    for label, group in run["gf_summary"].groupby("label", sort=False):
        group = group.sort_values("gf_time")
        clock = group.clock.iloc[0]
        x_key = axis if clock == "sgd_time" else "gf_time"
        identity = tuple(identities.get_group(label).reference_id)
        key = (clock, identity, tuple(group.gf_time), tuple(group[x_key]))
        if key not in groups:
            groups[key] = ([], group, x_key)
        groups[key][0].append(label)
    return list(groups.values())


def plot_results(run, metric, axis, intervals, show_floor, show_gf=False):
    references = gf_plot_groups(run, axis) if show_gf and metric in GF_METRICS and "gf_summary" in run else []
    independent = any(group.clock.iloc[0] == "reference_time" for _, group, _ in references)
    fig = Figure(figsize=(8, 7 if independent else 4.3), layout="constrained")
    if independent:
        ax, gf_ax = fig.subplots(2, 1, sharey=True)
        gf_ax.set(xlabel="Population GF time (independent reference)", title="Population reference")
    else:
        ax = fig.subplots()
    entries = {e["label"]: e for e in run["config"]["optimizers"]}
    colors = {}
    for label, group in run["summary"].groupby("label", sort=False):
        trains_bias = effective_mode(run["config"], entries[label]) == "trainable_bias"
        if metric == "bias" and not trains_bias:
            continue
        legend = label
        if metric in ("bias_risk", "bias_mismatch"):
            legend += " (learned)" if trains_bias else " (imposed zero)"
        if axis == "gf_time":
            mapped = run["gf_summary"].loc[run["gf_summary"].label == label].set_index("step")
            x = mapped.loc[group.step, "gf_time"].to_numpy()
        else:
            x = group[axis].to_numpy()
        line, = ax.plot(x, group[metric+"_mean"], label=legend, lw=1.8)
        colors[label] = line.get_color()
        if intervals:
            ax.fill_between(x, group[metric+"_low"], group[metric+"_high"], color=line.get_color(), alpha=.16)
    for labels, group, x_key in references:
        target = ax if group.clock.iloc[0] == "sgd_time" else gf_ax
        legend = ("Centered GF" if group.field.iloc[0] == "centered" else "Joint GF") + " · " + " / ".join(labels)
        x = group[x_key].to_numpy()
        color = colors[labels[0]]
        target.plot(x, group[metric+"_mean"], color=color, ls="--", lw=1.8, label=fill(legend, 64))
        if intervals:
            target.fill_between(x, group[metric+"_low"], group[metric+"_high"], color=color, alpha=.08)
    ax.set_xlabel({"step": "Optimizer steps", "samples": "Fresh samples processed", "gf_time": "SGD GF time (kη/rₛ)"}[axis])
    for panel in fig.axes:
        if show_floor and metric in GF_METRICS:
            panel.axhline(0. if metric == "gap_to_floor" else run["floor"], color=".35", ls=":", label="Rank floor")
        panel.set_ylabel(next(name for name, value in METRICS.items() if value == metric))
        panel.grid(alpha=.18)
        panel.legend(fontsize=8)
    return figure_png(fig)


def figure_png(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    return buf.getvalue()


def plot_stability(run):
    names = {"bounded_finite": ("Bounded finite", "#447d70"), "exploding_finite": ("Exploding finite", "#d28a36"),
             "nonfinite": ("Nonfinite", "#b24b4b"), "numerical_failure": ("Numerical failure", "#776494")}
    counts = run["runs"].groupby(["label", "status"], sort=False).size().unstack(fill_value=0)
    counts = counts.reindex([e["label"] for e in run["config"]["optimizers"]])
    fig = Figure(figsize=(8, max(3, .30*len(counts)+1.6)), layout="constrained")
    ax = fig.subplots()
    left = np.zeros(len(counts))
    for status, (label, color) in names.items():
        if status in counts:
            fractions = counts[status].to_numpy() / run["config"]["model"]["replicates"]
            ax.barh(counts.index, fractions, left=left, color=color, label=label)
            left += fractions
    ax.invert_yaxis()
    ax.set(xlim=(0, 1), xlabel="Fraction of planned replicates")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.18), ncols=2, fontsize=8)
    return figure_png(fig)


def sensitivity_series(run):
    """Group endpoints only when all effective settings other than matrix rate agree."""
    endpoints = run["summary"].sort_values("step").groupby("label", sort=False).tail(1).set_index("label")
    groups = {}
    for entry in run["config"]["optimizers"]:
        mode = effective_mode(run["config"], entry)
        settings = {k: v for k, v in entry.items() if k not in ("label", "lr")}
        settings["centering_mode"] = mode
        if mode == "trainable_bias":
            settings.setdefault("bias_initialization", run["config"]["model"].get("bias_initialization", "normal"))
        else:
            for key in ("bias_initialization", "bias_rule", "bias_lr"):
                settings.pop(key, None)
        signature = tuple(sorted(settings.items()))
        groups.setdefault(signature, []).append((entry["label"], entry["lr"]))
    names = {value: name for name, value in ALGORITHMS.items()}
    series = []
    for signature, points in groups.items():
        settings = dict(signature)
        algo, mode = settings["algorithm"], settings["centering_mode"]
        arm = MODES[mode].split(" (")[0]
        if mode == "trainable_bias":
            arm += f" ({settings['bias_initialization']})"
        title = f"{names.get(algo, algo)} · {arm}"
        # Distinguish a sweep of e.g. batch size from a matrix-rate sweep.
        peers = [dict(s) for s in groups if dict(s)["algorithm"] == algo and
                 dict(s)["centering_mode"] == mode and
                 dict(s).get("bias_initialization") == settings.get("bias_initialization")]
        for key, value in settings.items():
            if any(p.get(key) != value for p in peers):
                title += f" · {key}={value}"
        labels, rates = zip(*points)
        frame = endpoints.loc[list(labels)].assign(matrix_rate=rates).sort_values("matrix_rate")
        series.append((title, frame))
    return series


def plot_sensitivity(run, metric, intervals):
    fig = Figure(figsize=(8, 4.3), layout="constrained")
    ax = fig.subplots()
    for label, points in sensitivity_series(run):
        rates = points.matrix_rate.to_numpy()
        style = "none" if points.matrix_rate.duplicated().any() else "-"
        line, = ax.plot(rates, points[metric+"_mean"], lw=1.4, linestyle=style, marker="o", ms=4, label=label)
        if intervals:
            ax.vlines(rates, points[metric+"_low"], points[metric+"_high"], color=line.get_color(), lw=1.1)
        missing = points.n_available < points.n_planned
        if missing.any():
            ax.plot(rates[missing], [.025]*missing.sum(), transform=ax.get_xaxis_transform(),
                    marker="x", linestyle="none", color=line.get_color())
    ax.set(xlabel="Matrix learning rate", ylabel="Final "+next(k.lower() for k,v in METRICS.items() if v == metric))
    ax.grid(alpha=.18)
    ax.legend(fontsize=8)
    return figure_png(fig)


def plot_selection(run, view):
    entries = run["config"]["optimizers"]
    if len(entries) <= 8:
        return run
    with st.expander("Plot filters", expanded=True):
        a, b = st.columns(2)
        algorithms = list(dict.fromkeys(e["algorithm"] for e in entries))
        names = {value: name for name, value in ALGORITHMS.items()}
        chosen = a.selectbox("Show optimizer", ["all", *algorithms],
                            format_func=lambda s: names.get(s, "All optimizers"),
                            index=1 if len(entries) > 12 else 0, key="ox_show_algorithm")
        selected = [e for e in entries if chosen == "all" or e["algorithm"] == chosen]
        rates = sorted({e["lr"] for e in selected})
        if view != "Learning-rate sensitivity" and len(rates) > 1:
            default = 1+len(rates)//2 if view == "Trajectories" and len(selected) > 8 else 0
            rate = b.selectbox("Show matrix rate", ["all", *rates], index=default,
                               format_func=lambda s: "All rates" if s == "all" else str(s),
                               key="ox_show_rate_"+view)
            if rate != "all":
                selected = [e for e in selected if e["lr"] == rate]
        st.caption(f"Plot shows {len(selected)} of {len(entries)} conditions. Downloads include the complete run.")
    labels = {e["label"] for e in selected}
    selected_tables = {name: run[name][run[name].label.isin(labels)]
                       for name in ("runs", "summary", "gf_runs", "gf_summary") if name in run}
    return {**run, "config": {**run["config"], "optimizers": selected}, **selected_tables}


def show_results(draft):
    run = st.session_state.get("ox_run")
    if run is None:
        return
    st.header("Results")
    st.caption(str(run["path"]))
    if run.get("gf_warning"):
        st.warning(run["gf_warning"])
    if "gf_runs" in run:
        failed = run["gf_runs"][run["gf_runs"].status == "failed"]
        if not failed.empty:
            st.warning(f"Population GF failed for {len(failed)} condition–replicate pairs. "
                       "Optimizer results remain available. GF means require every planned replicate.")
            with st.expander("Population GF solver failures"):
                st.dataframe(failed[["label", "replicate", "clock", "error"]], hide_index=True, width="stretch")
    if draft != run["config"]:
        st.info("Current controls differ from the displayed experiment.")
    view = st.radio("Result view", ["Trajectories", "Stability", "Learning-rate sensitivity"],
                    horizontal=True, key="ox_view")
    shown = plot_selection(run, view)
    mode_set = {effective_mode(shown["config"], e) for e in shown["config"]["optimizers"]}
    if mode_set - {"trainable_bias"}:
        st.caption("Exact Centering and Oracle Recentered enforce zero bias mismatch at every step. "
                   "A trainable bias learns its centering and can move away from a balanced start.")
    if view == "Stability":
        png = plot_stability(shown)
        filename = "stability.png"
    else:
        a, b = st.columns(2)
        available = [name for name, field in METRICS.items() if field+"_mean" in run["summary"]]
        if "trainable_bias" not in mode_set and "Scalar bias" in available:
            available.remove("Scalar bias")
        if view == "Learning-rate sensitivity":
            risk_names = [s for s in available if METRICS[s] in ("population_risk", "feature_risk", "bias_risk")]
            metric = METRICS[a.selectbox("Endpoint quantity", risk_names, key="ox_rate_metric")]
            intervals = b.checkbox("Show 95% intervals", value=True, key="ox_rate_ci")
            png = plot_sensitivity(shown, metric, intervals)
            filename = f"{metric}_by_matrix_rate.png"
            st.caption("Points are complete-cohort means at the planned endpoint. "
                       "A cross at the bottom marks a rate with missing endpoints. "
                       "Each curve holds the other optimizer and model settings fixed.")
        else:
            metric = METRICS[a.selectbox("Quantity", available, key="ox_metric")]
            axes = {"Optimizer steps": "step", "Samples processed": "samples"}
            saved_gf = shown.get("gf_summary")
            if (saved_gf is not None and not saved_gf.empty and saved_gf.clock.eq("sgd_time").all()
                    and set(saved_gf.label) == set(shown["summary"].label)):
                axes["SGD GF time"] = "gf_time"
            axis_name = b.radio("Horizontal axis", axes.keys(), index=int(run["config"]["protocol"] == "samples"),
                                horizontal=True, key="ox_axis_"+run["config"]["protocol"])
            a, b = st.columns(2)
            intervals = a.checkbox("Show 95% intervals", value=True, key="ox_ci")
            floor = b.checkbox("Show rank floor", value=True, key="ox_floor",
                               disabled=metric not in GF_METRICS)
            show_gf = False
            if saved_gf is not None and metric in GF_METRICS:
                show_gf = st.checkbox("Show population GF reference", value=True, key="ox_show_gf")
                if show_gf:
                    if saved_gf.clock.eq("sgd_time").any():
                        st.caption("Dashed GF curves follow the ordinary SGD clock t = kη/rₛ, where k is the number "
                                   "of updates. For a trainable scalar, the bias speed is rₛ × bias rate / η.")
                    if saved_gf.clock.eq("reference_time").any():
                        st.caption("The population reference panel has its own GF time axis. Momentum, Muon and other "
                                   "unmapped configurations are compared by optimizer updates or samples in the upper panel.")
                    st.caption("GF bands show pointwise uncertainty over the same initializations. "
                               "Conditions that share a GF solution and plotted grid appear on one dashed curve.")
            png = plot_results(shown, metric, axes[axis_name], intervals, floor, show_gf)
            filename = f"{metric}_{axes[axis_name]}.png"
    st.image(png)
    st.download_button("Download displayed figure", png, filename,
                       "image/png", key="ox_png", on_click="ignore")
    if view != "Stability":
        st.caption("Means use all planned replicates. Pointwise 95% t intervals use independent replicate IDs. "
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
        name = st.selectbox("Result file", list(run["files"]), key="ox_artifact")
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
    mode = st.radio("Experiment mode", ["Single optimizer", "Compare optimizers", "Parameter sweep",
                                        "Compare centering modes"],
                    horizontal=True, key="ox_mode")
    comparing = mode == "Compare centering modes"
    common = model_controls(comparing)
    gf_options = gf_controls()
    if gf_options:
        common["gf_reference"] = gf_options
    reopen()
    common["study_id"] = st.text_input("Experiment name", "optimizer_exploration", key="ox_study")
    if mode == "Compare optimizers":
        selected = st.multiselect("Optimizers", list(ALGORITHMS), default=list(ALGORITHMS), key="ox_multiple")
    else:
        selected = [st.selectbox("Optimizer", list(ALGORITHMS), key="ox_single")]
    if comparing:
        arms = st.multiselect("Centering conditions", list(CENTERING_ARMS), default=list(CENTERING_ARMS)[:3],
                              key="ox_center_arms")
        trains_bias = any(CENTERING_ARMS[arm][0] == "trainable_bias" for arm in arms)
        st.caption("Conditions share initial weights, fresh samples, and matrix optimizer settings. "
                   "Scalar settings apply to the trainable-bias conditions.")
    else:
        trains_bias = common["model"]["centering_mode"] == "trainable_bias"
    if comparing or not trains_bias:
        st.caption("Exact Centering differentiates the population trace. Oracle Recentered holds it fixed "
                   "when differentiating the same centered prediction.")
    a, b, c = st.columns(3)
    protocol = a.radio("Training budget", ["Fixed steps", "Fixed samples"], key="ox_protocol")
    common["protocol"] = "steps" if protocol == "Fixed steps" else "samples"
    common["budget"] = b.number_input("Steps per run" if protocol == "Fixed steps" else "Samples per run", 1,
                                      value=64 if protocol == "Fixed steps" else 2048,
                                      key="ox_budget_"+common["protocol"])
    common["save_every"] = c.number_input("Save every k steps", 1, value=4, key="ox_save")
    entries = [optimizer_controls(label, expanded=mode != "Compare optimizers", trains_bias=trains_bias)
               for label in selected]
    resolved = None
    try:
        if mode == "Parameter sweep":
            entries = sweep(entries[0])
        elif comparing:
            rate_text = st.text_input("Matrix learning rates (optional)", key="ox_center_rates",
                                      help="Enter a comma-separated grid, or leave blank to use the optimizer's matrix rate.")
            entries = compare_centering_entries(entries[0], arms, rate_text)
        resolved = backend.validate({**common, "optimizers": entries})
    except ValueError as exc:
        st.error(str(exc))
    allowed = resolved is not None
    if resolved:
        settings = pd.DataFrame(entries)
        if not comparing:
            settings["centering_mode"] = common["model"]["centering_mode"]
            if trains_bias:
                settings["bias_initialization"] = common["model"]["bias_initialization"]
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
