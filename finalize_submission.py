"""Verify real evidence, regenerate the link file and package only reviewable homework materials."""

import argparse
import ast
import hashlib
import json
import re
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def verify(root: Path) -> dict:
    """Check split integrity and saved predictions; accepts root; returns measured validation report."""
    config = json.loads((root / "config.json").read_text())
    splits = {name: pd.read_csv(root / "data" / f"{name}.csv", keep_default_na=False) for name in ("train", "validation", "development_test")}
    keys = {name: set(rows["text_sha256"]) for name, rows in splits.items()}
    assert not (keys["train"] & keys["validation"] or keys["train"] & keys["development_test"] or keys["validation"] & keys["development_test"])
    provenance = json.loads((root / "data/provenance.json").read_text())
    for name, record in provenance["splits"].items():
        assert hashlib.sha256((root / "data" / f"{name}.csv").read_bytes()).hexdigest() == record["sha256"]
    selection = json.loads((root / "evidence/selection_and_test.json").read_text())
    predictions = pd.read_csv(root / "evidence/development_test_predictions.csv")
    assert predictions["source_row"].tolist() == splits["development_test"]["source_row"].tolist()
    assert predictions["label"].tolist() == splits["development_test"]["label"].tolist()
    count = int((predictions["prediction"] == predictions["label"]).sum())
    assert count == selection["development_test"]["tp"] + selection["development_test"]["tn"]
    assert count / len(predictions) == selection["development_test"]["accuracy"]
    missing_docstrings = []
    for path in root.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        if not ast.get_docstring(tree):
            missing_docstrings.append(path.name + ":module")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not ast.get_docstring(node):
                missing_docstrings.append(path.name + ":" + node.name)
        assert not re.search(r"hf_[A-Za-z0-9]{20,}", source), "Possible secret in " + path.name
    assert not missing_docstrings, missing_docstrings
    hashes = json.loads((root / "evidence/model_sha256.json").read_text())
    for name, expected in hashes.items():
        assert hashlib.sha256((root / "models/final" / name).read_bytes()).hexdigest() == expected
    return {"split_hashes": "passed", "cross_split_exact_text_overlap": 0, "saved_test_predictions": "passed", "development_test_correct": count, "development_test_n": len(predictions), "model_file_hashes": "passed", "module_and_function_docstrings": "passed", "source_token_pattern_scan": "passed", "student_id": "filled" if config["student_id"] else "intentionally blank"}


def package(root: Path, allow_pending: bool) -> None:
    """Write the required links and ZIP; accepts root and pending override; returns None."""
    config = json.loads((root / "config.json").read_text())
    deployment = json.loads((root / "deployment.json").read_text()) if (root / "deployment.json").exists() else {}
    public_url = deployment.get("streamlit_url")
    if not public_url and not allow_pending:
        raise RuntimeError("Cloud URL not verified; cannot produce a final ZIP.")
    identifier = config["student_id"] or "STUDENT_ID_REQUIRED"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
        raise ValueError("Student ID contains unsupported filename characters.")
    link_file = root / f"Homework3_{identifier}_link.txt"
    link_file.write_text("Hugging Face Hub: https://huggingface.co/" + config["model_id"] + "\nStreamlit Community Cloud: " + (public_url or "PENDING - not yet deployed/verified") + "\n", encoding="utf-8")
    verification = verify(root)
    pending = []
    if not config["student_id"]:
        pending.append("Fill student_id in config.json, rename link/ZIP with actual student ID, regenerate evidence PDF and ZIP, and update deployed config.")
    if not deployment.get("hf_token_confirmed_by_student"):
        pending.append("Student must confirm HF_TOKEN is saved in Streamlit Cloud Secrets.")
    if not deployment.get("cloud_functional_check_passed"):
        pending.append("Complete the real public Cloud functional check.")
    verification.update(pending=pending, ready_for_submission=not pending)
    (root / "evidence/submission_checks.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    files = [path for path in root.iterdir() if path.is_file() and (path.suffix in {".py", ".txt", ".json"} or path.name == "Evidence_note.pdf")]
    files = [path for path in files if path.name != "Student_ID.txt" and (not path.name.startswith("Homework3_") or path == link_file)]
    files += [path for folder in (root / "evidence", root / "data") for path in folder.rglob("*") if path.is_file()]
    for path in files:
        assert path.name != "secrets.toml" and path.suffix != ".env"
    manifest = {str(path.relative_to(root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(files)}
    suffix = "_DRAFT" if not public_url else ""
    destination = root / f"Homework3_{identifier}{suffix}.zip"
    temporary = destination.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, path.relative_to(root).as_posix())
        archive.writestr("submission_manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        for name, expected in manifest.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected
    temporary.replace(destination)
    print(json.dumps({"zip": str(destination), "bytes": destination.stat().st_size, "files": len(manifest) + 1, "checks": verification}, indent=2))


def main() -> None:
    """Parse options and package the submission; no arguments; returns None."""
    print("Patch v1", flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--allow-pending", action="store_true", help="Produce a clearly marked draft before deployment.")
    args = parser.parse_args()
    package(args.root, args.allow_pending)


if __name__ == "__main__":
    main()
