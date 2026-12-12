"""Create a portable source/report ZIP with checksums; no GitHub login is needed to use it."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", "dist", "tmp",
                  ".mypy_cache", ".ruff_cache", ".cache"}
REQUIRED = {"README.md", "requirements.txt", "Makefile",
            "report/report-YU.pdf", "report/report-YU.md",
            "scripts/submission_demo.py", "scripts/build_report.py",
            "results/final_gradient_flow/figures/report_gradient_flow.png",
            "results/fixed_budget_primary_20261211/figures/report_learning_rate.png",
            "configs/final_project_validation.json", "src/experiments.py",
            "requirements-report.txt",
            "docs/EXPERIMENT_AB.md", "docs/EXPERIMENT_C.md",
            "scripts/final_gradient_flow.py", "configs/final_gradient_flow.json",
            "scripts/fixed_budget_sweep.py",
            "results/final_gradient_flow/metadata.json",
            "scripts/fixed_budget_primary.py", "configs/fixed_budget_primary.json",
            "results/fixed_budget_primary_20261211/metadata.json"}


def package_paths(root):
    """Use Git's tracked/nonignored files, or a safe filesystem walk in a source ZIP."""
    try:
        listing = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root, stderr=subprocess.DEVNULL).decode().split("\0")
        paths = [root / name for name in listing if name]
    except (OSError, subprocess.CalledProcessError):
        paths = list(root.rglob("*"))
    result = []
    for path in paths:
        relative = path.relative_to(root)
        if not path.is_file() or path.is_symlink() or EXCLUDED_PARTS.intersection(relative.parts):
            continue
        if relative.parts[:2] == ("results", "experiments"):
            continue
        if path.name in {"SUBMISSION_MANIFEST.json", ".DS_Store", ".Rhistory", ".coverage"} \
                or path.name.startswith(".env") or path.suffix in {".pyc", ".pyo"}:
            continue
        result.append(relative)
    return sorted(set(result))


def build_package(output=None, root=ROOT):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = Path(output) if output else root / "dist" / f"stats607-final-{stamp}.zip"
    paths = package_paths(root)
    missing = REQUIRED.difference(path.as_posix() for path in paths)
    if missing:
        raise ValueError("Required files missing; run make report first: " + ", ".join(sorted(missing)))
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root,
                                         stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root,
                                             stderr=subprocess.DEVNULL, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    files = [(relative, (root / relative).read_bytes()) for relative in paths]
    manifest = {"created_utc": stamp, "source_commit": commit,
                "working_tree_modified": dirty,
                "file_count": len(files),
                "files": {path.as_posix(): {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                          for path, data in files}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for relative, data in files:
            archive.writestr("quadratic-dynamics-toolkit/" + relative.as_posix(), data)
        archive.writestr("quadratic-dynamics-toolkit/SUBMISSION_MANIFEST.json",
                         json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    with ZipFile(output) as archive:
        failed = archive.testzip()
        if failed:
            raise ValueError(f"Archive integrity check failed: {failed}")
    return output, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New ZIP path; existing archives are preserved")
    args = parser.parse_args()
    try:
        output, manifest = build_package(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {output}\n{manifest['file_count']} files; source, tests, report and saved evidence included.")


if __name__ == "__main__":
    main()
