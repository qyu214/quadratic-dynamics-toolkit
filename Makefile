PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
.PHONY: all simulate analyze figures clean test

all: simulate analyze figures width256 fixed-alpha

simulate:
	$(PYTHON) -m src.simulation --config config.json --output results/raw/trajectories.csv

analyze:
	$(PYTHON) -m src.analyze --raw results/raw/trajectories.csv --output results/summary.csv --endpoints results/endpoints.csv

figures:
	$(PYTHON) -m src.figures --raw results/raw/trajectories.csv --summary results/summary.csv --endpoints results/endpoints.csv --out results/figures

test:
	$(THREAD_ENV) $(PYTHON) -m pytest -q

clean:
	rm -f results/raw/trajectories.csv results/raw/run_metadata.json results/summary.csv results/endpoints.csv
	rm -f results/figures/*.png results/figures/*.pdf
	rm -f results/width256/raw/*.csv results/width256/raw/*.json
	rm -f results/width256/summary.csv results/width256/checkpoints.csv
	rm -f results/width256/figures/*.png results/width256/figures/*.pdf
	rm -f results/fixed_alpha/raw/*.csv results/fixed_alpha/raw/*.json
	rm -f results/fixed_alpha/summary.csv results/fixed_alpha/endpoints.csv
	rm -f results/fixed_alpha/figures/*.png results/fixed_alpha/figures/*.pdf

.PHONY: width256

width256:
	bash scripts/run_d256_width.sh

.PHONY: fixed-alpha

fixed-alpha:
	bash scripts/run_fixed_alpha.sh

# Project 3 performance targets
WORKERS ?= 4
REPEATS ?= 3
THREAD_ENV = OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.PHONY: profile complexity benchmark parallel stability-check

profile:
	mkdir -p results/performance
	$(PYTHON) -c 'import json; from pathlib import Path; c=json.loads(Path("configs/d256_width_pilot.json").read_text()); c["student_widths"]=[64]; c["n_replicates"]=1; Path("results/performance/profile_config.json").write_text(json.dumps(c,indent=2))'
	$(THREAD_ENV) $(PYTHON) -m cProfile -o results/performance/baseline.prof -m src.simulation --config results/performance/profile_config.json --output results/performance/profile_trajectories.csv
	$(THREAD_ENV) $(PYTHON) -m cProfile -o results/performance/optimized.prof -m scripts.memory_algorithmic optimized

complexity:
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_complexity

benchmark:
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_full_study --repeats $(REPEATS) --workers $(WORKERS)

parallel:
	$(THREAD_ENV) $(PYTHON) -m scripts.run_optimized_study --config configs/d256_width_pilot.json --workers $(WORKERS) --output results/performance/parallel_width256/trajectories.csv

stability-check:
	$(PYTHON) -m scripts.stability_check --tight --output results/performance/stability_baseline.csv --summary results/performance/stability_baseline_summary.md
	$(PYTHON) -m scripts.stability_check_optimized --tight --output results/performance/stability_optimized.csv --summary results/performance/stability_optimized_summary.md

# Preserve the original Project 3 one-trajectory smoke test.
.PHONY: demo-project3
demo-project3:
	$(THREAD_ENV) $(PYTHON) -m scripts.run_optimized_study --config configs/demo.json --workers 1 --output results/performance/demo/trajectories.csv
	$(PYTHON) -c 'import pandas as pd; p="results/performance/demo/trajectories.csv"; d=pd.read_csv(p); assert len(d)==21 and d.population_risk.notna().all(); print(f"Demo OK: {len(d)} saved time points; final risk = {d.population_risk.iloc[-1]:.6g}")'

# Phase 1: JSON-configurable comparisons, with a fresh output folder each run.
CONFIG ?= configs/phase1_demo.json
.PHONY: demo experiment
demo:
	$(THREAD_ENV) $(PYTHON) -m src.experiments --config configs/phase1_demo.json

experiment:
	$(THREAD_ENV) $(PYTHON) -m src.experiments --config "$(CONFIG)" --workers $(WORKERS)

# Bounded numerical benchmark suite. Select a fresh directory for each rerun.
BENCHMARK_DIR ?= results/performance/numerics-local
DIMENSIONS ?= 256 512
.PHONY: benchmark-numerics report-numerics
benchmark-numerics:
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group baseline --dimensions $(DIMENSIONS) --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/baseline.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group risk --dimensions $(DIMENSIONS) --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/risk.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group scaling --dimensions $(DIMENSIONS) --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/scaling.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group teacher --dimensions $(DIMENSIONS) --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/teacher.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group streaming --dimensions $(DIMENSIONS) --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/streaming.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group controls --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/controls.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group stiffness --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/stiffness.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_numerics --group memory --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/memory.jsonl"
	$(THREAD_ENV) $(PYTHON) -m scripts.benchmark_pipeline --repeats $(REPEATS) --output "$(BENCHMARK_DIR)/pipeline.jsonl"

report-numerics:
	$(THREAD_ENV) $(PYTHON) -m scripts.report_numerics --input "$(BENCHMARK_DIR)"

# Integrated final-project scenario and reproducible validation (UI deps required).
VALIDATION_DIR ?= results/final_project_validation-local
.PHONY: demo-final validate-final
demo-final:
	$(THREAD_ENV) $(PYTHON) -m src.experiments --config configs/final_project_validation.json

validate-final:
	$(THREAD_ENV) $(PYTHON) -m scripts.validate_final_project --output "$(VALIDATION_DIR)" --repeats $(REPEATS)

# Optional local research UI: install requirements-ui.txt first.
UI_PORT ?= 8501
.PHONY: ui
ui:
	$(THREAD_ENV) $(PYTHON) -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port $(UI_PORT) --server.headless true --browser.gatherUsageStats false

# Final hand-in: checked example, optional report rebuild, and portable source ZIP.
.PHONY: submission-demo report submission-package
submission-demo:
	$(THREAD_ENV) $(PYTHON) -m scripts.submission_demo

report:
	$(THREAD_ENV) $(PYTHON) -m scripts.build_report

submission-package:
	$(PYTHON) -m scripts.package_submission

# Optional experimental SGD; the validated GF CLI/UI are unchanged.
# Course entry point: fixed sample budget, three rates, no UI dependency.
.PHONY: demo-course
demo-course:
	$(THREAD_ENV) $(PYTHON) -m scripts.course_demo --config configs/sgd_course_demo.json

.PHONY: demo-sgd validate-sgd
demo-sgd:
	$(THREAD_ENV) $(PYTHON) -m src.sgd_experiments --config configs/sgd_demo.json

SGD_VALIDATION_DIR ?= results/sgd-validation-local
validate-sgd:
	$(THREAD_ENV) $(PYTHON) -m scripts.validate_sgd --output "$(SGD_VALIDATION_DIR)"

SGD_SPECTRAL_DIR ?= results/sgd-spectral-local
.PHONY: validate-sgd-spectral
validate-sgd-spectral:
	$(THREAD_ENV) $(PYTHON) -m scripts.sgd_spectral_study --output "$(SGD_SPECTRAL_DIR)"


# Formal scientific experiments. Set a new output path for every rerun.
GF_STUDY_DIR ?= results/final_gradient_flow-reproduction
SGD_PRIMARY_DIR ?= results/fixed_budget_primary-reproduction
.PHONY: experiment-ab experiment-c
experiment-ab:
	$(THREAD_ENV) $(PYTHON) -m scripts.final_gradient_flow --config configs/final_gradient_flow.json --output "$(GF_STUDY_DIR)"

experiment-c:
	$(THREAD_ENV) $(PYTHON) -m scripts.fixed_budget_primary --config configs/fixed_budget_primary.json --output "$(SGD_PRIMARY_DIR)"

