"""Exercise the real Streamlit app and uploaded model using Streamlit's official AppTest API."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


def main() -> None:
    """Test real model outputs and error handling; no parameters; returns None or raises on failure."""
    print("Patch v1", flush=True)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception, app.exception
    app.button[0].click().run()
    assert "Please enter" in app.warning[0].value
    app.text_area[0].set_value("A" * 20001)
    app.button[0].click().run()
    assert "too long" in app.warning[0].value
    frame = pd.read_csv(ROOT / "data/validation.csv", keep_default_na=False)
    selected = pd.concat([rows.sample(n=6, random_state=5160) for _, rows in frame.groupby("label")])
    records = []
    for row in selected.itertuples():
        app.text_area[0].set_value(row.text)
        app.button[0].click().run(timeout=180)
        assert not app.exception, app.exception
        assert len(app.metric) == 1 and app.metric[0].value.endswith("%")
        observed = app.subheader[0].value
        expected = "Attack payload" if row.label == 1 else "Benign request"
        records.append({"source_row": row.source_row, "text_sha256": row.text_sha256, "expected": expected, "observed": observed, "confidence_display": app.metric[0].value, "correct": expected == observed})
    report = {"tested_at_utc": datetime.now(timezone.utc).isoformat(), "method": "Streamlit AppTest, real CPU pipeline loading the uploaded pinned Hub model", "scope": "Functional smoke test on 12 reused validation samples, not another held-out performance estimate or Cloud browser test", "empty_input": "passed", "overlong_input": "passed", "confidence_percentage": "passed", "rendered_without_exceptions": True, "student_id": "intentionally blank pending student entry", "cases": records, "correct": sum(row["correct"] for row in records), "total": len(records)}
    (ROOT / "evidence/local_app_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
