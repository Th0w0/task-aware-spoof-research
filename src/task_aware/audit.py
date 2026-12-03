"""Audit local upstream checkouts without copying sources or downloading data."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def snapshot(root, required_files):
    root = Path(root).resolve()
    if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("Path must be an upstream repository root")
    if git(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Upstream checkout must be clean, including untracked files")
    revision = git(root, "rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected an immutable SHA-1 Git revision")
    hashes = {}
    for name in required_files:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing file or path outside repository: {name}")
        git(root, "ls-files", "--error-unmatch", "--", name)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    licenses = [name for name in hashes if Path(name).name.upper().startswith(("LICENSE", "COPYING"))]
    return {"revision": revision, "files_sha256": hashes,
            "license_files": licenses, "license_review": "pending",
            "publication_allowed": False}


def validate_baseline(config):
    expected = {"ssl": "XLS-R-0.3B", "backend": "AASIST",
                "representative_layers": [5, 14, 24], "joint_steps": 50000,
                "sparsity_warmup_steps": 5000, "model_lr": 0.0002,
                "auxiliary_lr": 0.02, "further_distillation_steps": 25000,
                "target_sparsities": [0.6, 0.75, 0.9]}
    for key, value in expected.items():
        if config.get("paper_reported", {}).get(key) != value:
            raise ValueError(f"Paper setting differs: {key}")
    if config.get("sparsity_definition") != "1 - remaining_params / original_params":
        raise ValueError("Sparsity must mean removed parameter fraction")
    if config.get("implementation_ready") is not False:
        raise ValueError("Implementation gate requires source and configuration review")
    required = {"loss", "prior_coefficient", "recovery_epochs", "parameter_scope", "xlsr_conversion"}
    if not required.issubset(config.get("unresolved", {})):
        raise ValueError("Missing unresolved configuration fields")
    return config["unresolved"]


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-config")
    check.add_argument("config", type=Path)
    snap = commands.add_parser("snapshot")
    snap.add_argument("checkout", type=Path)
    snap.add_argument("files", nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "check-config":
            pending = validate_baseline(json.loads(args.config.read_text()))
            print(json.dumps({"config_valid": True, "implementation_ready": False,
                              "unresolved": pending}, indent=2))
        else:
            print(json.dumps(snapshot(args.checkout, args.files), indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Audit failed: {error}\n")


if __name__ == "__main__":
    main()
