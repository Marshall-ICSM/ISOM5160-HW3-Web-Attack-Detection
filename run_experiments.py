"""Run the two predeclared candidates sequentially, preserving each real console log."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = [
    ["--backbone", "tiny", "--run", "tiny_lr1e4", "--epochs", "6", "--batch-size", "32", "--accumulation", "1", "--learning-rate", "0.0001"],
    ["--backbone", "distilbert", "--run", "distilbert_lr2e5", "--epochs", "5", "--batch-size", "8", "--accumulation", "4", "--learning-rate", "0.00002"],
]


def main() -> None:
    """Prepare data and execute candidate runs; no arguments; returns None or raises on failure."""
    print("Patch v1", flush=True)
    evidence = ROOT / "evidence"
    evidence.mkdir(exist_ok=True)
    if not (ROOT / "data/provenance.json").exists():
        with (evidence / "data-preparation.log").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-u", str(ROOT / "prepare_data.py")], stdout=stream, stderr=subprocess.STDOUT, check=True)
    for settings in EXPERIMENTS:
        run = settings[settings.index("--run") + 1]
        record = ROOT / "runs" / run / "run.json"
        if record.exists():
            import json
            if json.loads(record.read_text())["state"] == "complete":
                print(f"Already complete: {run}", flush=True)
                continue
            raise RuntimeError(f"Incomplete run exists: {run}. Inspect it before deciding how to recover.")
        print(f"Starting {run}", flush=True)
        with (evidence / f"{run}.log").open("w", encoding="utf-8") as stream:
            subprocess.run([sys.executable, "-u", str(ROOT / "finetune.py"), *settings], stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(f"Completed {run}", flush=True)


if __name__ == "__main__":
    main()
