"""Fine-tune a pinned backbone; log real epoch metrics and retain the best validation checkpoint."""

import argparse
import contextlib
import hashlib
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

PATCH = "Patch v1"
LABELS = {0: "benign", 1: "payload"}
BACKBONES = {
    "tiny": ("google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f"),
    "distilbert": ("distilbert/distilbert-base-uncased", "12040accade4e8a0f71eabdb258fecc2e7e948be"),
}


def save_json(path: Path, record: dict) -> None:
    """Write a JSON record atomically; accepts path and record, returns None."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(path)


def make_loader(frame: pd.DataFrame, tokenizer, batch_size: int, max_length: int, shuffle: bool) -> DataLoader:
    """Tokenise rows and build a loader; accepts data, tokenizer and settings; returns DataLoader."""
    encodings = tokenizer(frame["text"].tolist(), truncation=True, max_length=max_length, padding=False)
    rows = [{**{key: values[index] for key, values in encodings.items()}, "labels": int(label)} for index, label in enumerate(frame["label"])]
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle, collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8), num_workers=0, pin_memory=torch.cuda.is_available())


def evaluate(model, loader: DataLoader, device: torch.device) -> tuple[dict, list]:
    """Measure held-out predictions; accepts model, loader and device; returns metrics and rows."""
    model.eval()
    loss_sum, total = 0.0, 0
    gold, predictions, scores = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            output = model(**batch)
            probability = output.logits.float().softmax(-1)
            labels = batch["labels"].cpu().tolist()
            predicted = probability.argmax(-1).cpu().tolist()
            payload_scores = probability[:, 1].cpu().tolist()
            count = len(labels)
            loss_sum += float(output.loss) * count
            total += count
            gold.extend(labels)
            predictions.extend(predicted)
            scores.extend(payload_scores)
    tn, fp, fn, tp = confusion_matrix(gold, predictions, labels=[0, 1]).ravel().tolist()
    metrics = {"n": total, "loss": loss_sum / total, "accuracy": accuracy_score(gold, predictions), "f1_payload": f1_score(gold, predictions), "roc_auc": roc_auc_score(gold, scores), "tn": tn, "fp": fp, "fn": fn, "tp": tp, "false_positive_rate": fp / (tn + fp), "false_negative_rate": fn / (tp + fn)}
    return metrics, [{"label": label, "prediction": prediction, "payload_probability": score} for label, prediction, score in zip(gold, predictions, scores)]


def train(args: argparse.Namespace) -> None:
    """Run one genuine fine-tuning experiment; accepts CLI settings and returns None."""
    root = args.root
    output_dir = root / "runs" / args.run
    output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_per_process_memory_fraction(0.50)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id, revision = BACKBONES[args.backbone]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision, num_labels=2, id2label=LABELS, label2id={label: index for index, label in LABELS.items()}, use_safetensors=True)
    model.to(device)
    train_frame = pd.read_csv(root / "data/train.csv", keep_default_na=False)
    val_frame = pd.read_csv(root / "data/validation.csv", keep_default_na=False)
    train_loader = make_loader(train_frame, tokenizer, args.batch_size, args.max_length, True)
    val_loader = make_loader(val_frame, tokenizer, args.batch_size * 2, args.max_length, False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    steps = math.ceil(len(train_loader) / args.accumulation) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * args.warmup_ratio), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    record = {
        "patch": PATCH, "base_model": model_id, "base_revision": revision,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": __import__("sys").version, "torch": torch.__version__,
        "device": str(device), "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "train_n": len(train_frame), "validation_n": len(val_frame),
        "train_sha256": hashlib.sha256((root / "data/train.csv").read_bytes()).hexdigest(),
        "validation_sha256": hashlib.sha256((root / "data/validation.csv").read_bytes()).hexdigest(),
        "training_metric_definition": "Online loss and accuracy over all training batches during each epoch; validation metrics use eval mode after epoch updates.",
        "selection_rule": "Maximise validation accuracy; break ties by lower validation loss. Stop after patience consecutive non-improving epochs or the configured epoch cap.",
        "mixed_precision": "float16 with GradScaler" if device.type == "cuda" else "float32",
        "history": [], "state": "training",
    }
    save_json(output_dir / "run.json", record)
    print(json.dumps({key: value for key, value in record.items() if key != "history"}), flush=True)
    best_key, stale, started = (-1.0, float("-inf")), 0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        optimizer.zero_grad(set_to_none=True)
        epoch_started = time.perf_counter()
        for step, batch in enumerate(train_loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            mixed = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()
            with mixed:
                result = model(**batch)
                group_size = min(args.accumulation, len(train_loader) - ((step - 1) // args.accumulation) * args.accumulation)
                loss = result.loss / group_size
            scaler.scale(loss).backward()
            count = len(batch["labels"])
            loss_sum += float(result.loss.detach()) * count
            correct += int((result.logits.argmax(-1) == batch["labels"]).sum())
            total += count
            if step % args.accumulation == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 200 == 0:
                print(json.dumps({"epoch": epoch, "batch": step, "batches": len(train_loader), "online_train_accuracy": correct / total, "seconds": round(time.perf_counter() - epoch_started, 1)}), flush=True)
        validation, predictions = evaluate(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": loss_sum / total, "train_accuracy": correct / total, "validation": validation, "seconds": time.perf_counter() - epoch_started}
        key = (validation["accuracy"], -validation["loss"])
        if key > best_key:
            best_key, stale = key, 0
            model.save_pretrained(output_dir / "best_model", safe_serialization=True)
            tokenizer.save_pretrained(output_dir / "best_model")
            record["best_epoch"] = epoch
            record["best_validation"] = validation
            val_predictions = val_frame[["source_row", "text_sha256", "label"]].copy()
            val_predictions["prediction"] = [p["prediction"] for p in predictions]
            val_predictions["payload_probability"] = [p["payload_probability"] for p in predictions]
            val_predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
        else:
            stale += 1
        record["history"].append(row)
        record["elapsed_seconds"] = time.perf_counter() - started
        save_json(output_dir / "run.json", record)
        print(json.dumps(row), flush=True)
        if stale >= args.patience:
            record["stop_reason"] = "patience_exhausted"
            break
    record.setdefault("stop_reason", "epoch_cap_reached")
    record["state"] = "complete"
    record["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    save_json(output_dir / "run.json", record)
    print(json.dumps({"run": args.run, "best_epoch": record["best_epoch"], "best_validation": record["best_validation"], "stop_reason": record["stop_reason"]}), flush=True)


def main() -> None:
    """Parse experiment settings and start training; takes no parameters and returns None."""
    print(PATCH, flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=5160)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
