"""Anonymously verify published model files against the actually trained local model."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Marshall136/ISOM5160-HW3-Web-Attack-Detector"


def main() -> None:
    """Verify immutable remote files; no parameters; returns None, raising on any mismatch."""
    print("Patch v1", flush=True)
    info = HfApi(token=False).model_info(MODEL_ID, files_metadata=True)
    assert not info.private
    remote = {entry.rfilename: entry for entry in info.siblings}
    records = []
    for local in sorted((ROOT / "models/final").iterdir()):
        if not local.is_file():
            continue
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        entry = remote[local.name]
        if entry.lfs:
            actual = entry.lfs.sha256
            method = "Remote LFS SHA-256 metadata"
        else:
            downloaded = Path(hf_hub_download(MODEL_ID, local.name, revision=info.sha, token=False))
            actual = hashlib.sha256(downloaded.read_bytes()).hexdigest()
            method = "Anonymous immutable-commit download SHA-256"
        assert actual == digest, local.name
        records.append({"file": local.name, "sha256": digest, "match": True, "method": method})
    report = {"model_id": MODEL_ID, "url": "https://huggingface.co/" + MODEL_ID, "revision": info.sha, "anonymous_access": True, "checked_at_utc": datetime.now(timezone.utc).isoformat(), "files": records, "all_match": True}
    (ROOT / "evidence/hub_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    config_path = ROOT / "config.json"
    config = json.loads(config_path.read_text())
    config.update(model_id=MODEL_ID, model_revision=info.sha)
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"model_id": MODEL_ID, "revision": info.sha, "verified_files": len(records), "anonymous_access": True}))


if __name__ == "__main__":
    main()
