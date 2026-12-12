# Final validation record

This record separates checks performed on December 11, 2026 from historical
measurements reused in the report. It is not a course-submission receipt.
The final content review, handout mapping and package audit are recorded in
`results/submission_validation/final_review/`.

## Assignment and scope

The original two-page `Final Project - due 12-11 (final presentations 12-8 and
12-10).pdf` in the author's Downloads folder was read directly. Its body says
`Submission Requirements (Due 12-10)`, which conflicts with the filename.
The source ZIP, one-to-three-page report and runnable example are the three
required deliverables. The detailed checklist in [FINAL_SUBMISSION.md](FINAL_SUBMISSION.md)
maps every report question and demo requirement to the delivered files.

The editable report was checked for the actual content of all four required
sections. Motivation identifies the computing problem, why comparison settings
matter, and the researchers and students who could benefit. Project Description
explains the model, workflow and course techniques, and distinguishes Projects
2/3 from the final additions. Results includes gradient-flow and SGD figures,
and a measured memory/runtime trade-off. Lessons Learned discusses cancellation,
output storage, random streams and rate selection, and explains the resulting
code changes. The report specifies the model and experimental settings and
discloses AI assistance.

The original Project 2/3 work is documented in `docs/PROJECT3_README.md`:
the simulation model, dense solver, initial scientific sweeps, low-rank vector
field and initial parallel runner precede the final project. The final report
does not present those as newly invented algorithms. The final additions are
the configurable command-line workflow, stable risk evaluation, streaming output,
numerical diagnostics, result bundles and the expanded scientific studies.

## Installation, tests and runnable example

Validation uses Python 3.13.15 on macOS arm64. A new virtual environment was
created outside the project directory and installed from `requirements-ui.txt`
(which includes the five-package CLI/test requirements). The sandbox could not
resolve PyPI; an escalated network attempt was interrupted before completion.
The successful installation instead used existing cached wheel archives through
`pip install --no-index --find-links /private/tmp/stats607-wheelhouse -r
requirements-ui.txt`. This is an isolated installation, not a copy of an
existing environment. It verifies package installation and execution on this
machine, but does not verify fresh downloads from PyPI or other platforms.

The install transcript is
`results/submission_validation/install-offline-ui-final.log`. Failed initial
attempts are preserved separately. `pip-check.log` reports no broken
requirements, and `pip-freeze.log` records the installed versions. The exact
commands, elapsed times, platform and thread limits are in
`results/submission_validation/clean_environment.json`.

Before the isolated installation, the existing project environment passed
**308 tests in 47.77 seconds**. It emitted five pandas warnings about the planned
removal of `float_precision`; there were no test failures. The warnings are
retained in `tests-existing-env.log`, not suppressed. The tests cover the
numerical reference, gradients, rank floors, reproducible seeds, retained and
streaming outputs, experiment configurations, UI state, SGD accounting and the
new scientific-study failure/reuse checks. The isolated environment also passed **308 tests in 66.83 seconds**, with the
same five deprecation warnings (`tests-clean-env.log`). Its `make submission-demo`
command passed in **6.24 seconds** end to end (5.52 seconds inside the demo),
well below the 30-minute requirement. The generated linear learning-curve PNG
was opened and visually checked for readable labels, curves, intervals and floors. `demo-clean-env-acceptance.json` records
all checks as passed and zero replay differences. An installable exact package
snapshot is saved as `requirements-validated.txt` in the validation folder.

The demo command runs the three-condition, three-initialization example and
then replays its saved resolved configuration. Acceptance checks inspect actual
files, finite risks, all requested time points, nine diagnostics, independent
rank floors and exact replay of deterministic outputs. Each of the two runs has
1,449 trajectory rows, 483 summary rows and three endpoint rows. Runtime excludes
dependency downloads; the reported end-to-end command time includes Python
startup and figure creation. The full 32-seed studies are separate commands.

## Fixed-budget SGD verification

The main Experiment C holds the model and sample count fixed at
`d=64, r=32, rs=16, alpha=beta=0.35, batch=128, N=65,536`.
It contains 18 rates with 32 replicates each and eight rates with 32 independent
validation replicates each: 832 scientific trajectories, plus two timing probes.

An independent audit recomputed all summary means, pointwise t intervals and
paired validation intervals from the run-level data. It checked all 800 finite
endpoints and 32 failed prefixes against 52,198 saved scalar observations,
regenerated 64 initial states, and verified pairing, disjoint seed streams and
source hashes. At `h=0.1`, all 32 paths became nonfinite. The five finite
excursions at `h=0.09` remain in the complete-cohort mean. No failed run was
silently dropped and no survivor-only mean was used for rate selection.

The main-grid minimum is `h=0.055`, with mean risk 0.0951291784. Its independent
validation mean is 0.0967652691, with pointwise 95% interval
[0.0948105547, 0.0987199835]. The paired `0.05 - 0.055` risk difference is
0.0000344797, with interval [-0.0006411302, 0.0007100896]; the report does not
claim a resolved difference between those two rates or a global optimum.
The audit and its executable check are saved in
`results/submission_validation/fixed_n_update/`.

After adding the two selection-design tests, the full isolated-environment
suite passed **310 tests**, with the same five pandas deprecation warnings.
The command completed in 41.70 seconds; `fixed_n_update/pytest.json` and
`pytest.log` record the command, environment, timing and full output.
Both the complete learning-rate figure and the compact report figure were
opened and checked for readable axes, intervals and failure annotations.

The final included test suite passed **309 tests in 50.58 seconds**, with the
same five pandas warnings. One obsolete configuration test was removed with
its experiment. Current evidence is in `results/submission_validation/final_scope/`.
The five retained shared helper functions are unchanged; `shared_helper_check.json`
checks their syntax trees against the execution-time source snapshot. The main
driver and all recorded fixed-N observations are unchanged. The independent
data audit passed again using that snapshot to check the original source hash.

## Reused computational evidence

The report's computational measurements were recomputed from saved raw CSV and
JSONL files, without repeating the benchmark simulations. The check and input
SHA-256 hashes are in
`results/submission_validation/historical_performance_audit.json`.

All six raw retained/streaming bundles were inspected: each contains nine
trajectories and 1,449 rows with finite risk and bias mismatch. The three timing
repeats per storage mode reuse the same model seeds. They measure performance
variation and do not increase the number of statistical replicates.

| Recomputed measurement | Retained | Streaming |
| --- | ---: | ---: |
| Median simulation and row collection | 2.461759 s | 2.509494 s |
| Median complete experiment | 3.022675 s | 3.066970 s |
| Median simulation-phase peak RSS | 199.65625 MiB | 174.03125 MiB |
| RHS evaluations per experiment | 53,154 | 53,154 |
| Accepted internal steps per experiment | 8,856 | 8,856 |

The saved summary's minima, medians and maxima match the raw timing records.
All 4,347 paired retained/streaming rows have exactly zero risk and bias
differences. The 1,449-row tighter-tolerance comparison gives maximum absolute
changes of `1.651240095768003e-7` in risk and `6.926103095494796e-7` in bias.
For the separate `(d, rs, saved points) = (512, 128, 501)` case, the raw JSONL
records give median RSS of 637.703125 MiB for retained automatic risk evaluation
and 93.75 MiB for streaming. These are historical macOS measurements and include
library imports in process peak RSS; they are not universal memory or speed bounds.

The broader numerical archive contains 426 measurement records across ten
JSONL files, plus 15 reference-validation records. Its 144 risk-evaluation
records agree with the dense reference to at most `3.33e-16` absolute error.
It includes initial and near-fit states, solver/tolerance comparisons, output
storage, scaling and small-system stiffness. The earlier baseline stability CSV contains 11 parameter conditions, all marked
PASS with zero nonfinite values, warnings, monotonicity violations or floor
violations. Only the optimized stability summary is present in this snapshot;
its corresponding raw CSV is absent, so its 11-pass statement was not independently
audited. The report relies on the retained/streaming raw evidence above.
Agreement and tolerance sensitivity are checks, not certified ODE error bounds.
The original measurements, environments and source hashes remain available under
`results/performance/` and `results/final_project_validation/`.

The low-rank runtime result highlighted in the README and report was checked
directly against `results/performance/numerics/scaling.jsonl`. At d=2048 and
rs=32, the median RK45 trajectory time was 0.261802625 seconds for the original
implementation and 0.085737250 seconds with low-rank risk evaluation and compact
teacher storage, a ratio of 3.0535. Both used T=2, 21 saved points, the same
tolerances and 374 RHS evaluations. These timings exclude imports and setup.
The three raw repetitions, environment and file hashes are recorded in
`results/submission_validation/editorial_update/low_rank_check.json`.

## PDF, package and human actions

`results/submission_validation/cli_focus/pdf_qa.json` records the current
PDF hash, three-page count, required section text and visual inspection of all
three rendered pages. Earlier PDF checks are retained as historical records.
The report was built using the installed scientific environment plus the bundled
ReportLab/pypdf libraries; installing the optional report dependencies into the
new environment was not verified. The included PDF needs no build dependencies
to view. Extracted-package verification is recorded separately in this folder.

The earlier candidate ZIP was extracted to a new temporary directory with no `.git`
or virtual environment. All 649 packaged file hashes and sizes matched its
manifest, imports came from the extracted source, and the same isolated Python
ran `make submission-demo` successfully. Internal demo time was 13.48 seconds
(the first run also initialized a plotting cache); all acceptance and replay
checks passed. Evidence is in `results/submission_validation/extracted_candidate/`.
The fixed-budget submission candidate also passed extraction, all 759 manifest
hash/size checks, and the demo with imports from the extracted source. The demo
took 5.78 seconds internally; verification including extraction took 7.20 seconds.
Evidence is under
`results/submission_validation/fixed_n_update/extracted_candidate/`.
The final-scope candidate passed all 701 manifest hash/size checks and the demo
in 5.69 seconds internally (7.14 seconds including extraction and verification).
Its evidence is in `results/submission_validation/final_scope/extracted_candidate/`.
The final ZIP is checked again after packaging; its verification record is
supplied in `dist/final-package-verification/` so recording that result
does not change the archive being verified.

The final source package excludes Git metadata, virtual environments, caches and
temporary rendering files. Its manifest describes the actual delivered snapshot;
the working directory itself has no `.git` metadata. Historical Git references
and source hashes identify provenance, not an unmade final commit or remote push.

No course-site upload, instructor access check or classroom presentation is
claimed. The presentation notes are preparation for five minutes plus two
minutes of questions. The author still needs to confirm the course-site deadline,
upload requirements and receipt, verify the report's first-person wording, and
check the course policy for the disclosed AI assistance.
