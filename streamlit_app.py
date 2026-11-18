"""Local research interface. Launch from the repository with `make ui`."""
from io import BytesIO
import json

import pandas as pd
import streamlit as st

from src import ui_support as ui
from src.experiment_config import CONSTRAINT_WEIGHTS


st.set_page_config(page_title="Quadratic Dynamics", page_icon="📈", layout="wide")


def shared_settings(constrained=False):
    base = dict(ui.DEFAULTS)
    with st.sidebar:
        st.header("Shared settings")
        st.caption("Used by every condition unless overridden in the comparison table.")
        pair = st.columns(2)
        base["alpha"] = pair[0].number_input("Teacher decay α", min_value=0.0, value=0.35, step=0.05, key="alpha", disabled=constrained)
        base["beta"] = pair[1].number_input("Covariance decay β", min_value=0.0, value=0.35, step=0.05, key="beta", disabled=constrained)
        if constrained:
            st.caption("α and β come from the constrained sweep below; these shared values are ignored.")
        base["d"] = st.number_input("Ambient dimension d", min_value=1, value=16, step=1, key="d")
        pair = st.columns(2)
        base["r"] = pair[0].number_input("Teacher rank r", min_value=1, value=8, step=1, key="r")
        base["rs"] = pair[1].number_input("Student width rs", min_value=1, value=4, step=1, key="rs")
        base["time_max"] = st.number_input("Maximum GF time", min_value=0.001, value=10.0, step=1.0, key="time_max")
        pair = st.columns(2)
        base["replicates"] = pair[0].number_input("Replicates", min_value=1, value=2, step=1, key="replicates")
        base["seed"] = pair[1].number_input("Random seed", min_value=0, value=20261019, step=1, key="seed")
        init = st.selectbox("Weight initialization", ["Paper: std = 1/√d", "Custom Gaussian std"], key="init_mode")
        if init == "Custom Gaussian std":
            base["initialization_std"] = st.number_input("Gaussian standard deviation", min_value=1e-10,
                                                         value=0.1, format="%.6g", key="init_std")
        base["bias_initialization"] = st.selectbox("Bias initialization", ["normal", "zero"], key="bias_init",
                                                   help="normal: b₀ ~ N(0,1); zero: b₀ = 0")
        with st.expander("Time grid and execution"):
            base["time_grid"] = st.selectbox("Saved time grid", ["log", "linear", "explicit"], key="time_grid")
            if base["time_grid"] == "explicit":
                text = st.text_area("Explicit times, including 0 and maximum GF time", "0, 0.02, 0.1, 1, 5, 10",
                                    key="explicit_times")
                # Parsing is deferred to validation so malformed input cannot hide results.
                base["times"] = text
            else:
                base["n_time_points"] = st.number_input("Saved time points", min_value=2, value=41, step=1,
                                                        key="n_time_points")
                if base["time_grid"] == "log":
                    base["time_start"] = st.number_input("First positive saved time", min_value=1e-10,
                                                         value=0.02, format="%.6g", key="time_start")
            workers = st.number_input("Worker processes", min_value=1, value=1, step=1, key="workers")
        with st.expander("Advanced Numerical Settings", expanded=False):
            st.caption("Optional settings shared by all conditions. Changes take effect only on Run Simulation.")
            base["method"] = st.selectbox(
                "Solver method", ["RK45", "DOP853", "LSODA"], key="method",
                index=["RK45", "DOP853", "LSODA"].index(ui.DEFAULTS["method"]),
                help="RK45 is the default. LSODA is restricted to at most 2,048 state variables by the backend.")
            base["risk_evaluator"] = st.selectbox(
                "Risk evaluator", ["auto", "blocked", "dense"], key="risk_evaluator",
                index=["auto", "blocked", "dense"].index(ui.DEFAULTS["risk_evaluator"]),
                help="auto: guarded low-rank formula; blocked: stable squared residuals; dense: original reference.")
            base["state_storage"] = st.selectbox(
                "State storage", ["retained", "stream"], key="state_storage",
                index=["retained", "stream"].index(ui.DEFAULTS["state_storage"]),
                help="stream discards sampled weights after evaluating risk and bias, reducing output memory.")
            base["rtol"] = st.number_input("Relative tolerance (rtol)", min_value=0.0,
                                           value=ui.DEFAULTS["rtol"], step=1e-9, format="%.2e", key="rtol")
            base["atol"] = st.number_input("Absolute tolerance (atol)", min_value=0.0,
                                           value=ui.DEFAULTS["atol"], step=1e-11, format="%.2e", key="atol")
            st.caption("Smaller tolerances usually cost more. These control local integration error, "
                       "not final risk error. Bias timescale δ remains 0.05.")
    return base, workers


def initial_table():
    # Nullable numeric columns stay editable when all overrides are blank.
    table = pd.DataFrame(index=range(3))
    for name in ui.TABLE_FIELDS:
        dtype = "Int64" if name in ui.INTEGER_FIELDS else ("Float64" if name in ("alpha", "beta", "time_max") else "string")
        table[name] = pd.Series([pd.NA] * 3, dtype=dtype)
    table["label"] = ["Reference", "Steeper covariance", "Lower teacher rank"]
    table.loc[1, "beta"] = 0.65
    table.loc[2, "r"] = 4
    return table


def condition_editor():
    if "comparison_table" not in st.session_state:
        st.session_state.comparison_table = initial_table()
    st.caption("Blank cells inherit shared settings. Add rows at the bottom; select rows to delete them. "
               "Use a unique label for each condition. Initialization std accepts 'paper' or a positive number.")
    columns = {
        "label": st.column_config.TextColumn("Condition", width="medium"),
        "initialization_std": st.column_config.TextColumn("Init std", help="paper or a positive number"),
        "bias_initialization": st.column_config.SelectboxColumn("Bias init", options=["normal", "zero"]),
    }
    for name in ("alpha", "beta", "time_max"):
        columns[name] = st.column_config.NumberColumn(name, format="%.4g")
    for name in ui.INTEGER_FIELDS:
        columns[name] = st.column_config.NumberColumn(name, step=1, format="%d")
    edited = st.data_editor(st.session_state.comparison_table, num_rows="dynamic", hide_index=True,
                            column_config=columns, width="stretch", key="condition_editor")
    st.session_state.comparison_draft = edited.copy()
    return edited


def adopt_run(run):
    st.session_state.completed_run = run
    st.session_state.figure_cache = {}
    st.session_state.archive_bytes = None


def saved_run_picker():
    with st.sidebar.expander("Open a saved run"):
        paths = sorted(ui.RESULTS_DIR.glob("*/metadata.json"), reverse=True) if ui.RESULTS_DIR.exists() else []
        # A directory is offered without loading its CSVs; incomplete runs get a
        # clear error on load. No model simulation is involved.
        choices = [str(p.parent) for p in paths]
        if choices:
            selection = st.selectbox("Saved experiment", choices, format_func=lambda p: p.rsplit("/", 1)[-1],
                                     key="saved_run")
            if st.button("Open results", key="open_results"):
                try:
                    adopt_run(ui.load_run(selection))
                except Exception as exc:
                    st.error(f"Could not open saved results: {exc}")
        else:
            st.caption("Completed runs will be available here after saving.")


def download(label, data, filename, mime, key):
    st.download_button(label, data=data, file_name=filename, mime=mime, key=key, on_click="ignore")


def show_results(experiment):
    run = st.session_state.get("completed_run")
    if run is None:
        st.info("Choose settings, then select Run Simulation. Results and downloads will appear here.")
        return
    st.divider()
    st.subheader(f"Results · {run.config['study_id']}")
    st.caption(f"Saved run: {run.path.name} · {run.metadata.get('trajectory_count', '?')} trajectories · "
               f"{run.metadata.get('simulation_seconds', 0):.2f} s simulation time")
    if experiment is None or json.dumps(experiment.to_dict(), sort_keys=True) != json.dumps(run.config, sort_keys=True):
        st.info("These results use the saved run's settings. Current controls differ; press Run Simulation to compute them.")
    plots, tables, provenance = st.tabs(["Learning curves", "Results tables", "Configuration & downloads"])
    with plots:
        options = st.columns(4)
        scale_label = options[0].radio("Axes", ["Linear", "Log-log"], key="plot_scale", horizontal=True)
        metric_label = options[1].radio("Quantity", ["Population risk", "Risk minus floor"], key="plot_metric")
        floors = options[2].checkbox("Show risk floors", value=True, key="show_floors")
        intervals = options[3].checkbox("Show 95% intervals", value=True, key="show_intervals")
        scale, metric = ("linear" if scale_label == "Linear" else "loglog"), ("risk" if metric_label == "Population risk" else "gap")
        labels = run.summary[["condition_id", "label"]].drop_duplicates()
        label_map = dict(zip(labels.condition_id, labels.label))
        selected = st.multiselect("Visible conditions", list(label_map), default=list(label_map),
                                   format_func=label_map.get, key=f"visible_{run.path.name}")
        if selected:
            key = (scale, metric, floors, intervals, tuple(selected))
            cache = st.session_state.figure_cache
            if key not in cache:
                summary = run.summary[run.summary.condition_id.isin(selected)]
                cache[key] = ui.figure_downloads(summary, scale, metric, show_floors=floors, show_intervals=intervals)
                # Bound session memory when trying many combinations of curves.
                if len(cache) > 8:
                    del cache[next(iter(cache))]
            figure = cache[key]
            st.image(figure["png"])
            buttons = st.columns(2)
            with buttons[0]:
                download("Download displayed PNG", figure["png"], f"{run.config['study_id']}_{metric}_{scale}.png", "image/png", "figure_png")
            with buttons[1]:
                download("Download displayed PDF", figure["pdf"], f"{run.config['study_id']}_{metric}_{scale}.pdf", "application/pdf", "figure_pdf")
        else:
            st.info("Select at least one condition to display.")
        if scale == "loglog":
            st.caption("Log axes omit t=0 and nonpositive values, including zero floors and nonpositive gaps. "
                       "Intervals with nonpositive lower limits are omitted. Saved results are never clipped.")
        st.caption("Dashed floors are representational lower bounds, not convergence claims. "
                   "Intervals are pointwise across initializations and undefined with one replicate.")
    with tables:
        st.write("Final-time statistics")
        st.dataframe(run.endpoints, hide_index=True, width="stretch")
        st.write("Learning-curve summaries")
        st.dataframe(run.summary, hide_index=True, width="stretch")
        with st.expander("Raw trajectory preview (first 1,000 rows)"):
            st.dataframe(pd.read_csv(BytesIO(run.files["trajectories.csv"]), nrows=1000), hide_index=True, width="stretch")
        if "solver_diagnostics.csv" in run.files:
            with st.expander("Solver diagnostics"):
                st.caption("Saved points differ from accepted integration steps. Timings describe this saved run.")
                st.dataframe(pd.read_csv(BytesIO(run.files["solver_diagnostics.csv"])),
                             hide_index=True, width="stretch")
    with provenance:
        st.write(f"Saved to `{run.path}`")
        st.caption("Downloads below contain the saved run, even if you have since edited the controls. "
                   "The ZIP contains the Phase 1 bundle and its original risk plots; use the plot tab for the displayed view.")
        choices = ["trajectories.csv", "summary.csv", "endpoints.csv", "resolved_config.json",
                   "config.json", "metadata.json", "conditions.json"]
        if "solver_diagnostics.csv" in run.files:
            choices.append("solver_diagnostics.csv")
        artifact = st.selectbox("Download artifact", choices, key="download_artifact")
        download(f"Download {artifact}", run.files[artifact], artifact,
                 "text/csv" if artifact.endswith("csv") else "application/json", "artifact_download")
        if st.session_state.archive_bytes is None:
            if st.button("Prepare complete run ZIP", key="prepare_zip"):
                st.session_state.archive_bytes = run.archive()
        if st.session_state.archive_bytes is not None:
            download("Download complete run ZIP", st.session_state.archive_bytes, f"{run.path.name}.zip", "application/zip", "zip_download")
        with st.expander("Complete resolved configuration"):
            st.json(run.config)
        with st.expander("Reproducibility metadata"):
            st.json(run.metadata)


def main():
    workspace = st.sidebar.selectbox("Workspace", ["Population gradient flow", "Optimizer Explorer"], key="workspace")
    if workspace == "Optimizer Explorer":
        from src.optimizer_ui import explorer
        explorer()
        return
    st.title("Quadratic Dynamics")
    st.caption("Explore population gradient flow · Commuting teacher–covariance models")
    mode = st.radio("Experiment mode", ["Single simulation", "Single-parameter sweep", "Custom comparison", "Constrained sweep"],
                    horizontal=True, key="experiment_mode")
    base, workers = shared_settings(constrained=mode == "Constrained sweep")
    if mode != "Custom comparison" and st.session_state.get("previous_mode") == "Custom comparison":
        st.session_state.comparison_table = st.session_state.comparison_draft.copy()
        st.session_state.pop("condition_editor", None)
    st.session_state.previous_mode = mode
    study_id = st.text_input("Experiment name", "research", key="study_id", help="Letters, numbers, hyphens, dots, and underscores")
    table, parameter, values = None, "beta", "0.2, 0.35, 0.6"
    relation, constant = "alpha+beta", 0.7
    if mode == "Single-parameter sweep":
        pair = st.columns([1, 3])
        parameter = pair[0].selectbox("Sweep parameter", ui.SWEEP_FIELDS, key="sweep_parameter")
        values = pair[1].text_input("Sweep values (comma-separated)", values, key="sweep_values")
    elif mode == "Custom comparison":
        table = condition_editor()
    elif mode == "Constrained sweep":
        pair = st.columns(2)
        relation = pair[0].selectbox("Fixed constraint", list(CONSTRAINT_WEIGHTS),
                                     format_func=lambda value: {"alpha+beta": "α + β = c", "alpha+2*beta": "α + 2β = c"}[value],
                                     key="constraint_relation")
        constant = pair[1].number_input("Constant c", min_value=0.0, value=0.7, step=0.05, key="constraint_c")
        values = st.text_input("Beta values (comma-separated)", "0.1, 0.2, 0.3", key="constraint_betas")
        weight = CONSTRAINT_WEIGHTS[relation]
        st.caption(f"α = c − {weight}β. Choose 0 ≤ β ≤ {constant/weight:g}. "
                   "Each beta creates one condition; other shared settings stay fixed.")
    experiment, error = None, None
    try:
        if base["time_grid"] == "explicit":
            base["times"] = ui.sweep_values("time_max", base["times"])
        experiment = ui.build_experiment(base, mode, study_id=study_id, workers=workers,
                                         parameter=parameter, values=values, table=table, relation=relation, c=constant)
    except (ValueError, TypeError) as exc:
        error = str(exc)
    allowed = experiment is not None
    if error:
        st.error(f"Please correct the experiment settings: {error}")
    else:
        trajectories, rows, reasons = ui.workload(experiment)
        st.caption(f"{len(experiment.conditions)} conditions · {trajectories} trajectories · {rows:,} saved observations · "
                   "Editing settings does not start a simulation.")
        with st.expander("Preview resolved conditions", expanded=mode == "Constrained sweep"):
            st.dataframe(pd.DataFrame([{"label": c.label, **c.config.to_dict()} for c in experiment.conditions]),
                         hide_index=True, width="stretch")
        if reasons:
            st.warning("Potentially expensive run: " + ", ".join(reasons) +
                       ". Runtime depends on the dynamics; this may take minutes or longer and use substantial memory.")
            # Confirmation belongs to these settings, not an earlier smaller run.
            confirmation_key = "allow_" + "_".join(c.config.condition_id for c in experiment.conditions) + f"_{workers}"
            allowed = st.checkbox("I understand; allow this larger run", key=confirmation_key)
    if st.button("Run Simulation", type="primary", disabled=not allowed, key="run_simulation"):
        try:
            with st.spinner("Running and saving the experiment…"):
                completed = ui.execute_experiment(experiment)
            adopt_run(completed)
            st.success("Simulation complete. Results and reproducibility files are saved.")
        except Exception as exc:
            st.error(f"Simulation failed: {exc}. Previous completed results remain available. "
                     "If a run directory was created, its metadata records the failure.")
    saved_run_picker()
    show_results(experiment)


if __name__ == "__main__":
    main()
