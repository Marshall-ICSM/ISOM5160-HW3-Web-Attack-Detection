"""Download the pinned homework dataset and create reproducible, disjoint splits."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

DATASET_ID = "YangYang-Research/web-attack-detection"
DATASET_REVISION = "ed876f54831cc3ea599c782e9844145b81f60d9e"
SEED = 5160
PATCH = "Patch v1"


def prepare(root: Path, train_n: int, val_n: int, test_n: int) -> None:
    """Create balanced splits and provenance; parameters are root and split sizes; returns None."""
    destination = root / "data"
    destination.mkdir(parents=True, exist_ok=True)
    source = Path(hf_hub_download(DATASET_ID, "dataset.csv", repo_type="dataset", revision=DATASET_REVISION))
    frame = pd.read_csv(source, keep_default_na=False)
    original_n = len(frame)
    original_columns = list(frame.columns)
    frame["source_row"] = range(original_n)
    frame["text"] = frame["Sentence"].astype(str).str.strip()
    frame["label"] = pd.to_numeric(frame["Label"], errors="coerce")
    invalid = (~frame["label"].isin([0, 1])) | (frame["text"].str.len() == 0)
    invalid_n = int(invalid.sum())
    frame = frame.loc[~invalid].copy()
    frame["label"] = frame["label"].astype(int)
    frame["text_sha256"] = frame["text"].map(lambda value: hashlib.sha256(value.encode()).hexdigest())
    conflicts = frame.groupby("text_sha256")["label"].nunique()
    conflict_keys = set(conflicts[conflicts > 1].index)
    conflict_n = int(frame["text_sha256"].isin(conflict_keys).sum())
    frame = frame.loc[~frame["text_sha256"].isin(conflict_keys)]
    before = len(frame)
    frame = frame.drop_duplicates("text_sha256", keep="first")
    duplicate_n = before - len(frame)
    total = train_n + val_n + test_n
    selected = pd.concat([group.sample(n=total // 2, random_state=SEED) for _, group in frame.groupby("label")])
    train, rest = train_test_split(selected, train_size=train_n, stratify=selected["label"], random_state=SEED)
    val, test = train_test_split(rest, train_size=val_n, stratify=rest["label"], random_state=SEED + 1)
    splits = {"train": train, "validation": val, "development_test": test}
    for name, rows in splits.items():
        rows[["source_row", "text_sha256", "text", "label"]].to_csv(destination / f"{name}.csv", index=False)
    keys = {name: set(rows["text_sha256"]) for name, rows in splits.items()}
    assert not (keys["train"] & keys["validation"] or keys["train"] & keys["development_test"] or keys["validation"] & keys["development_test"])
    record = {
        "dataset_id": DATASET_ID, "dataset_revision": DATASET_REVISION,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_rows": original_n, "source_columns": original_columns,
        "label_map": {"0": "benign", "1": "payload"}, "seed": SEED,
        "selection": "Remove empty/invalid rows, conflicting exact-text labels and exact stripped-text duplicates; balanced random sample; stratified disjoint splits.",
        "invalid_or_empty_rows": invalid_n, "conflicting_label_rows": conflict_n,
        "duplicate_rows_removed": duplicate_n, "eligible_unique_rows": len(frame),
        "splits": {name: {"n": len(rows), "class_counts": rows["label"].value_counts().sort_index().to_dict(), "sha256": hashlib.sha256((destination / f"{name}.csv").read_bytes()).hexdigest()} for name, rows in splits.items()},
        "cross_split_exact_text_overlap": 0,
        "development_test_policy": "Evaluate once after selecting the winning candidate using validation only. This is not the official hidden benchmark.",
    }
    (destination / "provenance.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)


def main() -> None:
    """Parse split-size arguments and prepare data; takes no arguments and returns None."""
    print(PATCH, flush=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-n", type=int, default=40000)
    parser.add_argument("--val-n", type=int, default=6000)
    parser.add_argument("--test-n", type=int, default=6000)
    args = parser.parse_args()
    prepare(args.root, args.train_n, args.val_n, args.test_n)


if __name__ == "__main__":
    main()
