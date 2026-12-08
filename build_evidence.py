"""Build readable experiment tables, curves and the model card from measured JSON records."""

import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Marshall136/ISOM5160-HW3-Web-Attack-Detector"


def main() -> None:
    """Generate evidence from completed runs; takes no arguments and returns None."""
    print("Patch v1", flush=True)
    evidence = ROOT / "evidence"
    selected = json.loads((evidence / "selection_and_test.json").read_text())
    provenance = json.loads((ROOT / "data/provenance.json").read_text())
    rows, epoch_rows = [], []
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for column, name in enumerate(("tiny_lr1e4", "distilbert_lr2e5")):
        run = json.loads((ROOT / "runs" / name / "run.json").read_text())
        shutil.copy2(ROOT / "runs" / name / "run.json", evidence / f"{name}.json")
        rows.append({"run": name, "base_model": run["base_model"], "train_n": run["train_n"], "validation_n": run["validation_n"], "epochs_run": len(run["history"]), "epoch_cap": run["settings"]["epochs"], "best_epoch": run["best_epoch"], "learning_rate": run["settings"]["learning_rate"], "batch_size": run["settings"]["batch_size"], "accumulation": run["settings"]["accumulation"], "effective_batch_size": run["settings"]["batch_size"] * run["settings"]["accumulation"], "validation_accuracy": run["best_validation"]["accuracy"], "validation_loss": run["best_validation"]["loss"], "seconds": run["elapsed_seconds"], "stop_reason": run["stop_reason"]})
        history = run["history"]
        epochs = [row["epoch"] for row in history]
        axes[0, column].plot(epochs, [row["train_loss"] for row in history], "o-", label="Online training")
        axes[0, column].plot(epochs, [row["validation"]["loss"] for row in history], "o-", label="Validation")
        axes[0, column].set(title=name, ylabel="Cross-entropy loss")
        axes[1, column].plot(epochs, [row["train_accuracy"] for row in history], "o-", label="Online training")
        axes[1, column].plot(epochs, [row["validation"]["accuracy"] for row in history], "o-", label="Validation")
        axes[1, column].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0.90, 1.002))
        for axis in axes[:, column]:
            axis.axvline(run["best_epoch"], linestyle="--", color="gray", label="Selected epoch")
            axis.set_xticks(epochs)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        for row in history:
            epoch_rows.append({"run": name, "epoch": row["epoch"], "train_loss": row["train_loss"], "train_accuracy": row["train_accuracy"], "validation_loss": row["validation"]["loss"], "validation_accuracy": row["validation"]["accuracy"]})
    figure.savefig(evidence / "learning_curves.png", dpi=180)
    plt.close(figure)
    pd.DataFrame(rows).to_csv(evidence / "run_comparison.csv", index=False)
    pd.DataFrame(epoch_rows).to_csv(evidence / "epoch_metrics.csv", index=False)
    shutil.copy2(ROOT / "data/provenance.json", evidence / "data_provenance.json")
    model = ROOT / "models/final"
    license_path = hf_hub_download("distilbert/distilbert-base-uncased", "LICENSE", revision="12040accade4e8a0f71eabdb258fecc2e7e948be", local_files_only=True)
    shutil.copy2(license_path, model / "LICENSE")
    (model / "training_provenance.json").write_text(json.dumps({"data": provenance, "selection": selected, "runs": rows}, indent=2), encoding="utf-8")
    validation = selected["validation"]
    test = selected["development_test"]
    card = f'''---
language: en
license: apache-2.0
base_model: distilbert/distilbert-base-uncased
datasets:
- YangYang-Research/web-attack-detection
pipeline_tag: text-classification
tags:
- cybersecurity
- web-attack-detection
- educational
---

# HW3 Web-Attack Detector

Fine-tuned DistilBERT for the individual ISOM5160 Homework 3 assignment.
This is a teaching prototype, not a production security control.

## Labels and use

`0 = benign`, `1 = payload`. Use a Transformers text-classification pipeline.
Inputs are request/log-like text. Tokenisation uses the first 256 tokens with truncation.
Confidence is an uncalibrated model probability, not a security guarantee.

## Actual training and evaluation

- Base revision: `12040accade4e8a0f71eabdb258fecc2e7e948be`.
- Dataset revision: `{provenance['dataset_revision']}`.
- Balanced, exact-text-disjoint splits: 40,000 training / 6,000 validation / 6,000 development-test rows; seed 5160.
- Removed empty/invalid rows, conflicting exact-text labels and duplicate stripped texts before splitting.
- Full-parameter fine-tuning, learning rate 2e-5, physical batch 8, accumulation 4, AdamW weight decay 0.01, warmup ratio 0.1; max length 256; seed 5160.
- Selected epoch 5 by validation accuracy, with validation loss as tie-breaker; 5-epoch cap reached. The patience rule did not trigger.
- Validation: {validation['accuracy']:.6%}, {validation['tn'] + validation['tp']}/6000 correct.
- Untouched development test: {test['accuracy']:.6%}, {test['tn'] + test['tp']}/6000 correct; FP={test['fp']}, FN={test['fn']}.
- The official hidden benchmark has not been run by the teaching team; no official score is claimed.

## Limitations

Both candidates use the same dataset and may exploit source-specific patterns. Exact deduplication does not eliminate semantic or near-duplicate leakage. No external-domain evaluation was performed.
Validation loss rose late in training despite a small accuracy improvement, indicating overconfidence/overfitting risk.
The 9-case validation advantage over the tiny candidate is not a demonstrated statistically significant improvement.
Requests longer than the token limit lose their suffix, and the balanced evaluation does not reproduce real traffic attack prevalence.

## Assistance disclosure

OpenAI Codex assisted with requirements interpretation, code authoring/debugging, experiment execution, evidence preparation and deployment. The metrics above are from actual local training and evaluation logs. The student must review and understand the submission; it is not represented as unaided work.
'''
    (model / "README.md").write_text(card, encoding="utf-8")
    config_path = ROOT / "config.json"
    config = json.loads(config_path.read_text())
    config["model_id"] = MODEL_ID
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in model.iterdir() if path.is_file()}
    (evidence / "model_sha256.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(json.dumps({"model_files": len(hashes), "comparison": rows}, indent=2))


if __name__ == "__main__":
    main()
