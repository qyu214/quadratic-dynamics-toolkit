# Five-minute presentation and two-minute Q&A

These are speaking notes, not evidence that a presentation was delivered.
The previous version is preserved in the pre-finalization source archive.
Use the supplied report figure and saved results; a new slide deck is unnecessary.
Run `make submission-demo` beforehand and keep its acceptance file and figure open.

## 0:00–0:45: Motivation

My project is a simulation toolkit for quadratic-network learning dynamics,
which is related to my research. I want to compare spectra, student widths and
learning rates without losing track of the settings that generated a curve.
The statistical computing problem is making those comparisons reproducible and
checking that apparent differences are not numerical artifacts.

## 0:45–1:40: Approach

The model, dense reference and initial low-rank solver came from Projects 2 and 3.
The final project adds validated JSON experiments, a command-line workflow,
saved configurations and diagnostics, and more
careful numerical risk evaluation and output storage. Each run saves its random
seed convention, raw scalar trajectories, summaries and figures. The quick demo
checks its output and replays the saved configuration. Formal experiments use
more initializations and are separate from the demo.

## 1:40–3:15: Scientific results

Show `results/final_gradient_flow/figures/report_gradient_flow.png`.

In the anisotropy comparison, dimension, teacher rank and student width are
fixed. Keeping alpha plus beta equal to 0.7 gives a common approximation floor,
but the finite-time gaps differ. There are 32 paired initializations. Pairing
raw weights does not make the whitened initial states equal, so this is not an
isolation of one unique convergence mechanism.

The width comparison separates the rank-constrained approximation floor from
the finite-time error above it. The initialization has the same expected
normalized student matrix at every width. Width changes both representation
and dynamics, so comparing total risk alone would hide part of the result.

Show `results/fixed_budget_primary_20261211/learning_rate_curve.png`.

For SGD, I hold the model, batch size and total of 65,536 samples fixed. The
main grid compares 18 learning rates, with 32 paired initializations and sample
streams per rate. The lowest mean risk occurs at h=0.055, close to h=0.05.
Risk rises sharply at larger rates, and all 32 paths at h=0.1 become nonfinite.
The comparison retains every failed path. Independent validation uses fresh
seeds to assess the selected rate and the surrounding low-risk region. It
does not resolve the small difference between 0.05 and 0.055. This is a finite
candidate comparison, not a theoretical global optimum.

## 3:15–4:15: Computational result

Show the report's retained-versus-streaming table. In the recorded macOS
benchmark, streaming reduced peak memory from about 200 to 174 MiB and was
slightly slower. It removes the stored sequence of sampled weight matrices;
it does not remove the solver's working memory. The implementations agreed,
and tighter-tolerance comparisons separately checked observable accuracy.

## 4:15–5:00: Lessons and scope

The main computing lesson is to check correctness before interpreting speed or
scientific patterns. Cancellation needs a stable fallback; timings need a stated
workload; seeds and saved time points are different kinds of replication.
Independent validation also shows how uncertain a selected learning rate can be.
The deliverable is a small local research tool for diagonal Gaussian models.
Noncommuting models, general scaling laws and checkpointing are outside this
course project. The next practical step is to reuse these checks in later studies.

## Likely questions

**What is new relative to Projects 2 and 3?** The final report identifies the
inherited equations and solver. The configurable workflow, additional numerical
and storage checks, integrated demo, expanded scientific comparisons and
independently evaluated SGD search are final-project contributions.

**Why report risk minus a floor?** Width limits the best representable teacher.
Subtracting that attainable approximation error separates it from the remaining
finite-time optimization error; it does not estimate ODE error.

**Are 161 saved times 161 replicates?** No. Each trajectory has one initialization;
its time points are dependent observations. The formal GF studies have 32
initializations per condition. Timing repetitions measure performance variability.

**What does a learning rate mean here?** The reported h matches GF time. The
weight step is h times student width, and the bias step is h divided by delta.
At fixed samples, a larger h also gives more effective GF time, but may add
noise, discretization error or instability.

**Is the selected rate optimal?** Only within the tested main-grid candidates for
the stated model and budget. Validation is independent of selection, and nearby
rates may be statistically indistinguishable.

**Did AI assist?** Yes. I used ChatGPT to support code development, computational
experiments, and report writing.
