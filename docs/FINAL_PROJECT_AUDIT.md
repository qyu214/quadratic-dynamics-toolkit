> Historical validation record, preserved without changing the measurements. See [FINAL_VALIDATION.md](FINAL_VALIDATION.md) for the December 11 submission checks and [../README.md](../README.md) for current scope.

# Final-project audit and delivery evidence

Reviewed November 18, 2026. Starting revision:
`0cbb423eec9681b9eb4b612812bd035857340e9a` on
`feature/final-project-validation` (draft PR #5). This update preserves the
commuting population-GF model and its default settings. It does not merge the
branch into `main` or submit anything to the course.

**Publication status:** these reviewed changes are supplied as a local ZIP and
binary Git patch. They have not been uploaded to GitHub. Automatic approval
review rejected creating the report blob because the user's remote-write
authorization was not explicit. No alternative remote write was attempted.
PR #5 therefore remains at the starting revision above. The prepared CI workflow
is included in the files but has not been activated or run on GitHub.

## Overall assessment

The project already had a substantial reusable backend and interface. The
main remaining course-delivery gaps were a concise formal report, a checked
example someone else could replay, a portable submission package, and independent
verification in another environment. Those are now provided. The original
handout asks for research-software/statistical-computing improvements, a source
repository or ZIP, a 1–3 page report and a self-contained example runnable in
under 30 minutes. It does not require a new theorem, a new model or cloud hosting.

The official course filename and body disagree about December 10 versus 11.
The final Canvas date and presentation slot still require checking. The
repository is private, so a ZIP is the self-contained access route for a grader.
See [FINAL_SUBMISSION.md](FINAL_SUBMISSION.md) for the complete hand-in map.

## Fixes found by independent review

### 1. CSV text labels could disappear on reload

Pandas' default NA/type inference reinterpreted legal identifiers such as
`NA`, `null` and `001`. This could change labels or cause plotting groups to
disappear even though the saved numeric trajectories were intact. The fix
centralizes CSV reading, preserves text identifiers, explicitly parses floating
columns and preserves undefined one-replicate SD/MCSE/CI as NaN. It covers saved
results, raw previews and solver diagnostics. A converter-only draft worked on
pandas 2.2 but failed on pandas 3.1; the final explicit-dtype/NA handling passed
the new real save/load/plot regressions in both environments.

### 2. Float32 inputs conflicted with float64 error guards

The public low-level risk evaluator accepted float32 arrays while using float64
machine epsilon in its cancellation guard. The solver could also square
float32 covariance values before passing coefficients to a float64 solve. A
near-fit example gave 4.33835e-12 instead of the independently evaluated
4.19568e-12 (about 3.4% relative discrepancy). We now promote supplied weights
and covariance values at the numerical entry points. The float64 default path
and all existing model parameters remain the same. Tests compare the three
risk evaluators to an independent dense residual and verify that a float32
solve matches explicitly promoted input.

### 3. Missing configuration files produced an unnecessary traceback

The CLI now reports `OSError`/configuration failures through argparse with a
nonzero exit code and a concise message. It does not swallow solver RuntimeError
exceptions. Missing-file and existing-output cases were exercised directly.

## Verification actually completed

| Check | Evidence and result |
| --- | --- |
| New clean environment | Linux x86_64, Python 3.12.14; installed UI and report dependencies into an isolated venv; `pip check` clean |
| Complete test suite | **236 passed in 91.36 seconds**, no warnings; `results/final_project_audit/tests-linux.txt` |
| Exact dependency record | `results/final_project_audit/requirements-linux.txt` |
| Full final scenario | 3 conditions, 9 trajectories, 161 saved times each, 1,449 raw rows; retained/stream risk and signed-bias maximum difference both 0 |
| Solver work | Retained and stream have identical nfev/accepted-step/saved-point counts |
| Tighter tolerance sensitivity | Maximum saved-grid risk change 1.6512401e-7; bias change 6.9261031e-7; empirical sensitivity, not a certified error bound |
| Full-size AppTest | Both storage modes exercised through the real backend; changing numerical/plot settings and preparing downloads did not rerun the solver |
| Submission run/replay | Independent floor checks, exact resolved-config replay, artifact/count/grid checks; see `submission-demo-initial.json` |
| Extracted source package | Every file checked against its SHA-256 manifest; full demo ran from an extracted directory with no `.git` or `.venv`, using the clean environment; see `submission-demo-extracted.json` |
| Local web service | Clean-env Streamlit starts; health endpoint and homepage both return HTTP 200 |
| PDF report | Generated with a page-count guard and rendered for visual review; three pages |

The supplemental full-scenario run used the runtime scientific environment
(SciPy 1.17.0) plus the current UI packages. Its precise environment is recorded
in `supplemental-environment.json`. The clean full test suite and extracted
source demonstration used SciPy 1.18.1 and the other packages recorded in
`requirements-linux.txt`. Their evidence is kept separate. Supplemental timings
are smoke measurements, not a controlled new benchmark; retain the historical
Mac benchmark for reported performance comparisons.

Actual Chromium visual/click verification could not run because this execution
environment denied its Unix socket creation. HTTP checks and AppTest are useful
but do not replace a manual rehearsal on the presentation laptop. No browser
visual check is claimed.

## What the scientific example supports

For `d=256`, teacher rank `r=128`, student width `rs=32`, `alpha+beta=0.7`
and `T=80`, all three normalized covariance-weighted teacher spectra agree.
Their representational floor is

`sum(i**(-1.4), i=33..128) / sum(i**(-1.4), i=1..128) = 0.095631807356665`.

It agrees with the backend spectral-tail calculation and an explicitly
constructed rank-32 optimum evaluated with the original dense risk.

| alpha | beta | Mean risk at T=80 | Mean gap above floor | Gap / floor |
| ---: | ---: | ---: | ---: | ---: |
| 0.60 | 0.10 | 0.0964351569 | 0.0008033495 | 0.84% |
| 0.35 | 0.35 | 0.0993693531 | 0.0037375458 | 3.91% |
| 0.10 | 0.60 | 0.1177294032 | 0.0220975959 | 23.11% |

These are finite-time comparisons under a shared representational bound.
Equal raw parameter initialization W0 does not imply equal whitened student
initialization or equal initial risk. The experiment therefore does not isolate
one unique rate factor, prove that GF reaches the floor, or establish an
asymptotic scaling exponent. Three-seed pointwise t intervals are exploratory;
they are not exact-coverage guarantees, simultaneous bands, numerical-error
estimates or intervals for paired differences.

## Performance claim to keep

The historical macOS arm64 / Python 3.13 experiment used three fresh-process
timing repetitions of the same three model initializations per condition.
Median simulation/row-collection times were 2.462 s retained and 2.509 s
streaming; simulation-phase peak RSS was 199.7 versus 174.0 MiB. Thus streaming
saved about 13% measured peak memory and was about 2% slower in that example.
The larger saved-grid case in PERFORMANCE.md shows a larger memory benefit;
it is a different workload and should be labeled separately. Streaming removes
accumulated sampled-weight storage, not solver workspace, raw results or all
other memory use. More workers and larger grids do not imply better performance.

## New hand-in files and commands

- `report/report-YU.pdf`: the 3-page report; Markdown source is adjacent.
- `docs/PRESENTATION_NOTES.md`: a five-minute English script, Chinese prompts
  and likely Q&A.
- `make submission-demo`: runs the example, independently checks floors and
  verifies exact replay from the resolved config; saves `acceptance.json`.
- `make report`: rebuilds the supplied PDF after installing
  `requirements-report.txt`; rejects an output outside the 1–3 page limit.
- `make submission-package`: creates a source/report ZIP and per-file SHA-256
  manifest. It excludes Git metadata, venvs, caches and ad hoc experiments.
- `.github/workflows/tests.yml`: prepares Linux/Python 3.12 and macOS/Python
  3.13 checks for tests, demo, report and source packaging. A configured workflow
  is not itself evidence of a successful hosted run; inspect the PR checks.

## Remaining actions and boundaries

The deliverable is ready for code/report review and laptop rehearsal. The
instructor's exact deadline, presentation scheduling and actual Canvas upload
are separate actions. This branch remains a draft integration until the user
approves merging. Earlier PRs have not been closed. The original Project 3
repository and its historical outputs remain intact. New research models,
online SGD, cancellation/resume and cloud hosting remain outside this final
project's current scope.
