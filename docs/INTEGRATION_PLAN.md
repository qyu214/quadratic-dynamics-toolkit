# Final project consolidation plan

This is a proposed integration plan. No PR or branch was merged during this
validation task; none of PRs #1–#4 was retargeted or closed. Their heads and main
were inspected through GitHub and checked against the local commit graph.

## Current dependencies

| PR | Contribution | Current base | Head reviewed | Status |
|---|---|---|---|---|
| [#1](https://github.com/qyu214/quadratic-dynamics-toolkit/pull/1) | Phase 1 configurable simulations | `main` | `0a91e18` | Open draft |
| [#2](https://github.com/qyu214/quadratic-dynamics-toolkit/pull/2) | Streamlit research UI | `feature/phase1-configurable-simulations` | `465f9ce` | Open draft |
| [#3](https://github.com/qyu214/quadratic-dynamics-toolkit/pull/3) | Numerical performance backend | `feature/phase1-configurable-simulations` | `04197fe` | Open draft |
| [#4](https://github.com/qyu214/quadratic-dynamics-toolkit/pull/4) | Constrained sweeps and UI/backend integration | `feature/performance-numerics` | `c110b1f` | Open draft |

Main remains Project 3 commit `3d12a9234bab14620a4883a40fa068555eccf33b`.
PR #4 includes merge commit `534a91b`, which already combines PR #2's UI with
PR #3's backend and resolves their README/Makefile conflicts. Thus the integrated
branch already contains every head in the table, including Phase 1.
The snapshot is saved in
[`pr_snapshot.json`](../results/final_project_validation/pr_snapshot.json).

```mermaid
graph LR
    M["main: Project 3"] --> P1["PR #1: Phase 1"]
    P1 --> P2["PR #2: UI"]
    P1 --> P3["PR #3: performance"]
    P2 --> P4["PR #4: integrated constrained sweeps"]
    P3 --> P4
    P4 --> F["final-project-validation: advanced controls + validation"]
```

The arrows show ancestry, not a sequence of proposed merges. Read-only
`git merge-base --is-ancestor` checks confirmed that main and all four PR heads
are ancestors of the final validation branch. That branch was created directly
from `feature/constrained-parameter-sweeps`; this task performed no merge.

## Recommended route: one consolidated review against main

1. Review a consolidated **draft** from `feature/final-project-validation` to
   `main`. It contains the previously integrated features and this task's
   advanced controls, tests, demo config and validation evidence. Keep PRs #1–#4
   open as the historical focused reviews until the consolidated review is done.
2. Review both the full `main...feature/final-project-validation` diff and the
   smaller `c110b1f...feature/final-project-validation` delta. The latter adds no
   changes to GF, normalization, risk, configuration validation, or runner source.
   It exposes existing options in the UI and adds validation tooling.
3. Before approval, confirm the reviewed main/feature SHAs have not moved. Run
   the complete suite with UI dependencies, the final validation command, and
   the final demo on the presentation environment. Compare the saved numerical
   evidence rather than relying only on a mergeability indicator. If main or
   a parent PR changes, reconcile that change on the integration branch and
   repeat the affected checks before approving a new head.
4. **Only after the user's explicit approval**, merge the consolidated PR into
   main. Prefer a regular merge commit to preserve the reviewed ancestry and
   the provenance of the staged work. The integrated tree is the deliverable;
   separately merging the nested PRs is unnecessary and can reintroduce conflicts.
5. After the merged main is verified, close PRs #1–#4 as superseded with a link
   to the consolidated PR. Do not merge them again or delete feature branches
   before verification. Choose a stable demo tag/revision and update any
   presentation links to that approved revision.

This plan avoids squashing each nested PR independently, replaying the same
features more than once, or reopening conflicts already resolved by PR #4.
Squashing the final consolidated change is possible if a single-commit history
is desired, but it loses the branch-ancestry relationship used in this audit;
the earlier PRs would then need explicit superseded-state cleanup.

## Evidence and remaining gates

- Starting integrated branch: 217 tests passed. Current full suite: 228 tests
  passed, including Streamlit AppTest and all original cases.
- A fresh Python 3.13 environment installed the pinned demo dependencies and
  also passed all 228 tests and `pip check` on the same macOS machine.
- Requested d=256, r=128, rs=32, T=80 experiment completed in both storage modes
  through both the runner and the real Streamlit script.
- Floors agree independently; retained/streaming saved risks, biases and work
  counts agree. See [the validation report](FINAL_PROJECT_VALIDATION.md).
- Source diffs verify the GF solver, spectra, risk functions, mathematical
  conventions and backend tolerances are unchanged from the starting branch.
- The repository has no GitHub Actions workflow. This validation is local;
  adding a hosted full-suite check before approving main would provide a useful
  independent gate. The demo should use the tested Python/package environment.
- Approval to merge is still pending. No merge, PR closure, branch deletion,
  tag publication or change to the original Project 3 repository is authorized
  by this plan alone.
