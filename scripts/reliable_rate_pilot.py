"""Small paired online-SGD study of full-path reliability and fixed-budget risk."""
import argparse
import csv
from datetime import datetime, timezone
from functools import partial
import gzip
import os
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.stats import binomtest

from scripts.lr_pilot import DELTA, THREAD_VARS, explorer_spec, model
from src.dgps import make_diagonal_spectrum
from src.experiment_config import SimulationConfig
from src.experiments import _code_version, _save_json
from src.metrics import rank_risk_floor
from src.optimizer_experiments import _statistics, _trajectory, validate
from src.sgd_reliability import classify_path, reliable_boundary, summarize_rate


BUDGET = 256
TARGET = .70
CONFIDENCE = .95
SPLITS = {
    "screen": (49101, 49102, 16),
    "heldout": (49103, 49104, 32),
    "timing": (49105, 49106, 3),
}
# The geometric landmarks repeat the older pilot's observed transition regions.
# The older risk minimizer is read at round-trip precision and inserted separately.
GRIDS = {
    "isotropic16": [.0005, .001, .002, .004, .008, .008 * np.sqrt(2), .019,
                    .016 * np.sqrt(2), .032, .032 * np.sqrt(2)],
    "colored32": [.0005, .001, .002, .004, .008, .016, .016 * np.sqrt(2),
                  .032, .032 * np.sqrt(2), .064, .09],
}
PRIOR = Path(__file__).resolve().parents[1] / "results/lr_pilot/tuner_results.csv"
RAW_COLUMNS = ("case", "split", "lr", "replicate", "step", "population_risk", "bias_mismatch")


def study_plan():
    prior = pd.read_csv(PRIOR, converters={"best_lr": float}).set_index("case")
    conditions = {}
    for name, other_rates in GRIDS.items():
        previous = prior.loc[name]
        if (previous["batch"], previous.budget, previous.initialization) != (1, BUDGET, "standard"):
            raise ValueError(f"Incompatible historical condition {name}")
        old = float(previous.best_lr)
        conditions[name] = dict(
            model=model(int(previous.d), float(previous.beta), "standard"), previous_optimum=old,
            rates=sorted(set([old, *map(float, other_rates)])))
    # At most four distinct roles per case enter holdout. Diagnostics take the
    # place of a missing reliability choice, and evaluate the same neighbor rule.
    path_cap = sum(len(c["rates"]) * SPLITS["screen"][2] + 4 * SPLITS["heldout"][2]
                   + SPLITS["timing"][2] for c in conditions.values())
    return dict(
        horizon=BUDGET, batch_size=1, delta=DELTA, target=TARGET, confidence=CONFIDENCE,
        splits={k: dict(init_seed=a, data_seed=b, replicates=n) for k, (a, b, n) in SPLITS.items()},
        conditions=conditions, path_cap=path_cap, projected_time_cap_seconds=120, wall_cap_seconds=180,
        reliability_rule="Complete, no risk above 10*max(1,R0), terminal risk below R0, "
                         "both Q3 and Q4 mean risks below min(R0, Q1 mean); quarters cover steps 1..256.",
        screen_qualification="One-sided 95% exact binomial lower bound >= 0.70.",
        roles="Freeze largest qualifying grid rate, adjacent higher grid rate, minimum complete-cohort "
              "mean endpoint risk (lower rate breaks exact ties), and historical fixed-budget choice. "
              "If no rate qualifies, freeze the largest rate with observed success fraction >= 0.70 as a "
              "diagnostic anchor. If there is none, maximize observed success fraction (larger rate "
              "breaks ties). Include the next higher tested neighbor of that anchor. Holdout never reselects.",
        prior_source="results/lr_pilot/tuner_results.csv at 38bbeba",
    )


def explorer_settings(condition, rates, split, budget=BUDGET, *, split_settings=None):
    init, data, reps = SPLITS[split] if split_settings is None else split_settings
    spec = explorer_spec(condition["model"], budget, 1, {f"eta_{i}": rate for i, rate in enumerate(rates)},
                         (init, data), reps)
    spec.update(study_id="reliable_rate_" + split, save_every=1)
    return validate(spec)


def trajectory_runner(cfg):
    simulation = SimulationConfig(**cfg["model"])
    lam, teacher = make_diagonal_spectrum(simulation.d, simulation.beta, simulation.alpha, simulation.r)
    floor = rank_risk_floor(simulation.d, simulation.beta, simulation.alpha, simulation.rs, simulation.r)
    return partial(_trajectory, cfg, simulation, lam=lam, teacher=teacher, floor=floor)


def screen_choices(rows, old):
    """Freeze decision roles using screen data only. Rates may qualify in disjoint regions."""
    ordered = sorted(rows, key=lambda row: row["lr"])
    boundary = reliable_boundary([row["lr"] for row in ordered], [row["qualifies"] for row in ordered])
    eligible = [row for row in ordered if row["mean_risk"] is not None and np.isfinite(row["mean_risk"])]
    optimal = min(eligible, key=lambda row: (row["mean_risk"], row["lr"]))["lr"] if eligible else None
    roles = {"previous_optimum": old, "risk_optimum": optimal,
             "reliable_candidate": boundary["highest_qualifying"]}
    anchor = roles["reliable_candidate"]
    point_qualified = [row["lr"] for row in ordered if row["success_fraction"] >= TARGET]
    largest_point_qualified = max(point_qualified, default=None)
    if anchor is None:
        anchor = largest_point_qualified
        if anchor is None:
            anchor = max(ordered, key=lambda row: (row["success_fraction"], row["lr"]))["lr"]
        roles["diagnostic_only"] = anchor
    roles["higher_neighbor"] = next((row["lr"] for row in ordered if row["lr"] > anchor), None)
    return {"boundary": boundary, "highest_observed_fraction_at_target": largest_point_qualified,
            "roles": roles}


def measure(out, case, condition, split, rates, raw_writer, deadline, *, split_settings=None):
    cfg = explorer_settings(condition, rates, split, budget=BUDGET, split_settings=split_settings)
    _save_json(out / f"{case}-{split}.json", cfg)
    trajectory = trajectory_runner(cfg)
    runs, summaries = [], []
    for entry in cfg["optimizers"]:
        group = []
        for replicate in range(cfg["model"]["replicates"]):
            if perf_counter() > deadline:
                raise RuntimeError("Pilot elapsed-time cap reached")
            points, run = trajectory(entry, replicate)
            classification = classify_path([p["step"] for p in points], [p["population_risk"] for p in points],
                                           run["status"], BUDGET)
            key = dict(case=case, split=split, lr=entry["lr"], replicate=replicate)
            raw_writer.writerows((case, split, entry["lr"], replicate, p["step"], p["population_risk"],
                                  p["bias_mismatch"]) for p in points)
            group.append(classification)
            runs.append({**key, **run, **classification})
        summaries.append(dict(case=case, split=split, lr=entry["lr"],
                              **summarize_rate(group, target=TARGET, confidence=CONFIDENCE)))
    return runs, summaries


def paired_evaluation(heldout, roles):
    """Paired differences across all frozen distinct rates, with exact marginal discordance bounds."""
    records = []
    planned = SPLITS["heldout"][2]
    distinct = sorted({value for value in roles.values() if value is not None})
    for i, baseline in enumerate(distinct):
        left = heldout[heldout.lr == baseline].set_index("replicate").sort_index()
        for rate in distinct[i + 1:]:
            right = heldout[heldout.lr == rate].set_index("replicate").sort_index()
            if len(left) != planned or not left.index.equals(right.index) or not left.index.is_unique:
                raise ValueError("Incomplete paired replicate identities")
            for identity in ("initial_state_sha256", "data_seed_sequence", "noise_seed_sequence"):
                if not left[identity].equals(right[identity]):
                    raise ValueError(f"Unpaired {identity}")
            plus = int((right.success & ~left.success).sum())
            minus = int((left.success & ~right.success).sum())
            # Simultaneous bounds for the two categories in the paired 2x2 table.
            # This also gives a nondegenerate interval when no pairs disagree.
            ci_plus = binomtest(plus, planned).proportion_ci(1 - (1 - CONFIDENCE) / 2)
            ci_minus = binomtest(minus, planned).proportion_ci(1 - (1 - CONFIDENCE) / 2)
            differences = (right.terminal_risk - left.terminal_risk).dropna()
            mean, lower, upper, _ = _statistics(differences, planned)
            records.append(dict(
                baseline=baseline, lr=rate, n=planned, n_complete_pairs=len(differences),
                right_only_success=plus, left_only_success=minus, success_difference=(plus-minus)/planned,
                success_diff_low=ci_plus.low-ci_minus.high, success_diff_high=ci_plus.high-ci_minus.low,
                risk_difference=mean, risk_diff_low=lower, risk_diff_high=upper))
    return records


def timing_probe(out, plan):
    records = []
    for case, condition in plan["conditions"].items():
        cfg = explorer_settings(condition, [.001], "timing", budget=32)
        trajectory = trajectory_runner(cfg)
        entry = cfg["optimizers"][0]
        for rep in range(SPLITS["timing"][2]):
            start = perf_counter()
            points, run = trajectory(entry, rep)
            if len(points) != 33 or run["status"] != "bounded_finite":
                raise RuntimeError("Timing probe did not complete a short finite trajectory")
            records.append(dict(case=case, replicate=rep, steps=32, elapsed=perf_counter()-start))
    timing = pd.DataFrame(records)
    timing.to_csv(out / "timing.csv", index=False)
    return float(timing.groupby("case").elapsed.median().max() / 32 * BUDGET * plan["path_cap"])


def plot_results(out, decisions, summary):
    trajectories = pd.read_csv(out / "trajectories.csv.gz", converters={"lr": float, "population_risk": float})
    fig = Figure(figsize=(10, 8.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, len(decisions), squeeze=False)
    for col, (case, choice) in enumerate(decisions.items()):
        screen = summary[(summary.case == case) & (summary.split == "screen")].sort_values("lr")
        hold = summary[(summary.case == case) & (summary.split == "heldout")].sort_values("lr")
        ax = axes[0, col]
        for table, color, marker, label in ((screen, "#24547e", "o", "Screen"),
                                             (hold, "#b24b22", "s", "Held out")):
            p = table.success_fraction
            ax.errorbar(table.lr, p, yerr=np.maximum(0, [p-table.success_low, table.success_high-p]),
                        color=color, fmt=marker, ms=4, capsize=2, label=label)
        ax.axhline(TARGET, color="#555555", linestyle="--", linewidth=.9)
        qualified = screen[screen.qualifies]
        ax.scatter(qualified.lr, [-.10]*len(qualified), marker="^", color="#24547e", label="Clears screen")
        ax.set(xscale="log", xlabel="Matrix rate η", ylabel="Fraction with reliable progress", ylim=(-.14, 1.05),
               title="d=16, β=0" if case == "isotropic16" else "d=32, β=0.6")
        if col == 0:
            ax.legend(fontsize=8)
        ax = axes[1, col]
        for table, color, marker in ((screen, "#24547e", "o"), (hold, "#b24b22", "s")):
            valid = table[table.mean_risk.notna()]
            mean = valid.mean_risk
            ax.errorbar(valid.lr, mean, yerr=np.maximum(0, [mean-valid.risk_low, valid.risk_high-mean]),
                        color=color, fmt=marker, ms=4, capsize=2)
            missed = table[table.mean_risk.isna()]
            ax.scatter(missed.lr, [.98]*len(missed), transform=ax.get_xaxis_transform(), color=color, marker="x")
        ax.set(xscale="log", xlim=axes[0, col].get_xlim(),
               xlabel="Matrix rate η", ylabel="Mean terminal risk at 256 samples")
        finite = screen.mean_risk.dropna()
        if len(finite) and finite.max() > 10*finite.median():
            ax.set_yscale("symlog", linthresh=1.)
        ax = axes[2, col]
        anchor = choice["roles"]["reliable_candidate"] or choice["roles"]["diagnostic_only"]
        at = trajectories[(trajectories.case == case) & (trajectories.split == "heldout") & (trajectories.lr == anchor)]
        for rep in range(3):
            path = at[at.replicate == rep]
            ax.plot(path.step, path.population_risk, linewidth=.8, label=f"Rep {rep}")
        for tick in (64, 128, 192):
            ax.axvline(tick, lw=.6, color="grey", linestyle=":")
        if len(at) and at[at.replicate < 3].population_risk.max() > 10*at[at.step == 0].population_risk.median():
            ax.set_yscale("log")
        ax.set(xlabel="Fresh samples", ylabel="Population risk", title=f"First three held-out paths at η={anchor:.4g}")
        if col == 0:
            ax.legend(fontsize=8)
    fig.supxlabel("Bars are pointwise 95% intervals. Crosses mark incomplete risk cohorts. "
                  "Dotted vertical lines separate the four trend windows.", fontsize=9)
    fig.savefig(out / "reliable_progress.png", dpi=160)
    fig.savefig(out / "reliable_progress.pdf")


def run(out):
    if any(os.getenv(k) != "1" for k in THREAD_VARS):
        raise ValueError("Set BLAS/OpenMP thread counts to one before running the pilot")
    plan = study_plan()
    if plan["path_cap"] > 650:
        raise ValueError("Study exceeds its 650-path cap")
    out.mkdir(parents=True, exist_ok=False)
    _save_json(out / "plan.json", plan)
    started = perf_counter()
    deadline = started + plan["wall_cap_seconds"]
    meta = dict(schema="sgd-reliable-rate-pilot-v1", status="running", code=_code_version(),
                created=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
                platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                pandas=pd.__version__, blas_environment={key: os.getenv(key) for key in THREAD_VARS})
    _save_json(out / "metadata.json", meta)
    try:
        projection = timing_probe(out, plan)
        meta["projected_trajectory_seconds"] = projection
        if projection > plan["projected_time_cap_seconds"] or perf_counter() > deadline:
            raise RuntimeError("Pilot timing projection exceeds cap")
        all_runs, all_summaries, decisions = [], [], {}
        with gzip.open(out / "trajectories.csv.gz", "wt", newline="", encoding="utf-8", compresslevel=6) as raw:
            writer = csv.writer(raw)
            writer.writerow(RAW_COLUMNS)
            for case, condition in plan["conditions"].items():
                runs, summaries = measure(out, case, condition, "screen", condition["rates"], writer, deadline)
                all_runs.extend(runs)
                all_summaries.extend(summaries)
                decisions[case] = screen_choices(summaries, condition["previous_optimum"])
            _save_json(out / "frozen_screen.json", decisions)
            for case, condition in plan["conditions"].items():
                rates = sorted({r for r in decisions[case]["roles"].values() if r is not None})
                runs, summaries = measure(out, case, condition, "heldout", rates, writer, deadline)
                all_runs.extend(runs)
                all_summaries.extend(summaries)

        runs, summary = pd.DataFrame(all_runs), pd.DataFrame(all_summaries)
        runs["frozen_roles"] = [
            ",".join(role for role, value in decisions[row.case]["roles"].items() if value == row.lr)
            for row in runs.itertuples()]
        runs.to_csv(out / "runs.csv", index=False)
        summary.to_csv(out / "rates.csv", index=False)
        paired, roles = [], []
        for case, choice in decisions.items():
            hold = runs[(runs.case == case) & (runs.split == "heldout")]
            paired.extend(dict(case=case, **r) for r in paired_evaluation(hold, choice["roles"]))
            for role, rate in choice["roles"].items():
                if rate is None:
                    roles.append(dict(case=case, role=role, lr=None, evidence="no_candidate"))
                else:
                    row = summary[(summary.case == case) & (summary.split == "heldout") & (summary.lr == rate)].iloc[0]
                    roles.append(dict(case=case, role=role, lr=rate, evidence=row.rate_evidence,
                                      success_fraction=row.success_fraction, success_lcb=row.success_lcb,
                                      success_ucb=row.success_ucb, mean_risk=row.mean_risk))
        pd.DataFrame(paired).to_csv(out / "paired_heldout.csv", index=False)
        pd.DataFrame(roles).to_csv(out / "heldout_roles.csv", index=False)
        plot_results(out, decisions, summary)
        meta.update(status="complete", paths_measured=len(runs), paths_timing=len(plan["conditions"])*SPLITS["timing"][2],
                    elapsed_seconds=perf_counter()-started)
    except Exception as exc:
        meta.update(status="failed", error=str(exc))
        raise
    finally:
        _save_json(out / "metadata.json", meta)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    print(run(parser.parse_args().output))
