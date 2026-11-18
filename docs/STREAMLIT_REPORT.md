# Streamlit research interface: implementation and verification

## Branch and scope

`feature/streamlit-research-ui` starts at Phase 1 commit
`0a91e181f5ec12a85d2932534671461933f866ab` on
`feature/phase1-configurable-simulations`. The remote Phase 1 branch was checked
and matched that commit. This extension does not merge into Phase 1 or main.
The pre-existing untracked `configs/paper_fig1_gf.json` was left untouched and is
not part of these changes.

The interface is a local Streamlit application using the existing backend.
There are no changes to the GF equations, covariance/teacher construction,
normalization, risk-floor formula, solver tolerances, RNG convention, configuration
validator, experiment runner, summary calculation, or existing tests. Noncommuting
models and online SGD remain out of scope.

## Implementation

- `streamlit_app.py` contains the controls and result views. It supports single
  conditions, one-parameter sweeps, and an editable comparison table with row
  insertion, modification and deletion. Blank cells inherit shared settings.
- `src/ui_support.py` translates editor values into the existing
  `ExperimentConfig`, invokes `run_experiment`, loads saved bundles, estimates
  workload for warnings, and prepares plot/ZIP downloads. It does not import
  Streamlit and can be tested independently.
- `src/comparison.py` exposes its existing plotting logic as
  `comparison_figure`. The CLI wrapper keeps the Phase 1 output filenames and
  defaults. The optional gap view subtracts each condition's floor from its mean
  and interval bounds. It does not change summaries or rerun GF. Log plots mask
  nonpositive values and avoid connecting across masked gaps.
- Streamlit is optional in `requirements-ui.txt`, separate from core dependencies.
  `make ui` uses one BLAS thread per process and serves localhost on port 8501.
  `UI_PORT` overrides the port; telemetry and the first-run onboarding prompt
  are disabled by command-line settings.

A simulation starts only inside the Run Simulation button handler. A successful
run replaces the active saved result in session state. Plot options use that
result, with at most eight figure variants retained per session. Downloads use
saved data, and download buttons use `on_click="ignore"`. Editing controls does
not change the displayed numerical results; an explicit notice identifies stale
controls. Failures retain the previous completed result. Opening a saved run
loads files and never invokes the solver.

The UI saves the unchanged Phase 1 bundle: input/resolved configurations,
condition definitions, raw trajectories, summaries, endpoints, metadata, and
linear/log-log risk figures. The full ZIP contains those saved artifacts.
Displayed gap or filtered figures have separate PNG/PDF download buttons.
Saved numeric summaries use exact Python float parsing to avoid introducing
rounding changes near risk floors. Integer sweep parsing preserves large seeds
without passing them through a floating-point representation.

Defaults are d=16, r=8, rs=4, alpha=beta=0.35, maximum time 10, 41 saved points,
two replicates, paper Gaussian weights, normal bias, and one worker. Phase 1's
rtol=1e-8, atol=1e-10 and delta=0.05 are retained. Larger matrices, many trajectories,
long times, many worker processes, or large saved state/result sizes trigger a
warning and acknowledgment tied to the current settings. The warning is a
heuristic and does not predict exact runtime or peak memory.

## Exactly what was verified

Environment: Python 3.13.15, Streamlit 1.67.0, NumPy 2.5.5, SciPy 1.18.1,
pandas 3.1.1 and Matplotlib 3.11.2 on macOS ARM64. `pip check` found no broken
requirements. Streamlit 1.67 is the declared minimum for the optional UI/test
installation; other platforms and versions were not tested.

| Check | Result |
| --- | --- |
| Unmodified Phase 1 test suite before UI changes | 87 passed in 14.12 s |
| Final `make test` | **115 passed in 17.90 s**: all 87 existing + 22 adapter/figure + 6 Streamlit tests |
| `make demo` after plotting extraction | Completed; Phase 1 bundle and both figure scales saved |
| `make experiment CONFIG=configs/phase1_beta_sweep.json WORKERS=2` | Completed; two-worker JSON/CLI workflow preserved |
| `make ui` | Server started on 127.0.0.1:8501 |
| HTTP `/_stcore/health` | Returned `ok` |
| Exported gap figures | Linear and log-log PNGs visually inspected; PDFs also generated |
| Source preservation | Git diff confirmed the model, both numerical solvers, validator, runner, metrics and all pre-existing tests unchanged |
| Dependency and diff checks | `pip check` and `git diff --check` passed |

The 22 adapter/figure tests verify:

- Table inheritance, integer conversion, independent conditions, invalid rank,
  malformed/nonfinite values, duplicate conditions, and integer seed precision.
- Numeric/categorical sweeps and workload warning behavior.
- All three modes through the real backend: raw trajectories and summaries match
  direct Phase 1 execution exactly, and resolved configurations replay unchanged.
- Full saved artifacts and ZIP contents, correct file signatures for PNG/PDF,
  and loading a saved run without calling the solver.
- Per-condition floor subtraction, corresponding CI shifts, no summary mutation,
  correct zero/negative/t=0 masking, gaps in log lines, and rendering an all-zero gap.

The six Streamlit tests use the actual app script through
[Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest),
with small real GF runs rather than replacing successful simulations with mock
results. They verify:

1. Parameter editing causes no simulation. Clicking Run calls the backend once.
   Changing axes, metric, floors, intervals, preparing a ZIP, clicking downloads,
   or editing the next condition retains results without another backend call.
2. Rank sweeps, custom Gaussian initialization, zero bias, and two-worker execution.
3. Editor add/modify/delete state, preservation across mode changes, and running
   exactly the resulting custom conditions. Editor edits are supplied using
   AppTest's widget session state; this is not a browser mouse/keyboard test.
4. Invalid rank disables Run. An injected simulation failure displays a readable
   error and retains the previous completed result.
5. Expensive settings require acknowledgment; changing settings resets it.
6. Explicit time grids, accurate current-versus-saved configuration notices, and
   reopening a saved run in a fresh session without simulation.

One intermediate full-suite run hit the existing 20-second AppTest timeout during
a post-download widget rerun. The affected test then passed alone (2.94 s), the
entire Streamlit module passed (6.01 s), and the final full suite passed (17.90 s).
The cause was not reproduced or identified. No numerical tolerance or test timeout
was relaxed, and no test was removed. This observation is retained here rather
than presenting every intermediate run as successful.

## Verification limits and operational limits

A live visual/browser interaction check was attempted, but the browser tool
reported that local browser use is disabled in the app settings. Therefore browser
layout, actual browser table gestures, and operating-system download dialogs
were not manually verified. Startup, health, application behavior, editor state,
file payloads, and plotting were verified as described above.

This is a synchronous local research UI. Large runs and downloads are held in
memory; there is no background job queue or cancellation/resume workflow. Only
one completed run is active in a session, but previous runs remain on disk and
can be reopened. Session state resets when a browser connection is replaced.
The app has not been configured or tested for public multi-user deployment.

## Run it

From the repository's activated virtual environment:

```bash
python -m pip install -r requirements-ui.txt
make ui
```

Open http://127.0.0.1:8501. Stop the server with Ctrl-C in its terminal.
Use `make ui UI_PORT=8502` if the default port is occupied. See the README for
research workflows, configuration inheritance and download semantics.
