"""Select on validation only, then measure the winner on an untouched development test split."""

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from finetune import evaluate, make_loader, save_json

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Choose the completed candidate and evaluate once; no arguments; returns None."""
    print("Patch v1", flush=True)
    output = ROOT / "evidence/selection_and_test.json"
    if output.exists():
        raise FileExistsError("The development test was already evaluated. Preserve the original result.")
    candidates = []
    for name in ("tiny_lr1e4", "distilbert_lr2e5"):
        record = json.loads((ROOT / "runs" / name / "run.json").read_text())
        if record["state"] != "complete":
            raise RuntimeError(f"Candidate not complete: {name}")
        candidates.append((name, record))
    name, run = max(candidates, key=lambda item: (item[1]["best_validation"]["accuracy"], -item[1]["best_validation"]["loss"]))
    source = ROOT / "runs" / name / "best_model"
    destination = ROOT / "models/final"
    if destination.exists():
        raise FileExistsError(destination)
    shutil.copytree(source, destination)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.50)
    tokenizer = AutoTokenizer.from_pretrained(destination)
    model = AutoModelForSequenceClassification.from_pretrained(destination).to(device)
    frame = pd.read_csv(ROOT / "data/development_test.csv", keep_default_na=False)
    loader = make_loader(frame, tokenizer, 16, run["settings"]["max_length"], False)
    started = time.perf_counter()
    metrics, predictions = evaluate(model, loader, device)
    rows = frame[["source_row", "text_sha256", "label"]].copy()
    rows["prediction"] = [row["prediction"] for row in predictions]
    rows["payload_probability"] = [row["payload_probability"] for row in predictions]
    rows.to_csv(ROOT / "evidence/development_test_predictions.csv", index=False)
    result = {
        "selected_run": name, "base_model": run["base_model"], "best_epoch": run["best_epoch"],
        "selection_rule": "Choose highest validation accuracy; break ties by lower validation loss. Development-test labels not used for selection.",
        "validation": run["best_validation"], "development_test": metrics,
        "test_elapsed_seconds": time.perf_counter() - started,
        "tested_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_hidden_benchmark": "Not available; performed by the teaching team after submission.",
    }
    save_json(output, result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
