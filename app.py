"""Homework 3: CPU inference with the student's own fine-tuned Hub model."""

import json
from pathlib import Path

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from transformers import pipeline

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PATCH = CONFIG["patch"]
LABEL_NAMES = {"benign": "Benign request", "payload": "Attack payload"}


def validate_text(text: str, maximum: int) -> str:
    """Validate input; accepts text and maximum character count; returns stripped text or raises ValueError."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Please enter a request, URL path, query string or log entry.")
    if len(cleaned) > maximum:
        raise ValueError(f"Input is too long. Please use at most {maximum:,} characters.")
    return cleaned


@st.cache_resource(show_spinner="Loading the fine-tuned detector…")
def load_detector(model_id: str, revision: str):
    """Load the student's pinned Hub model on CPU; accepts Hub id/revision; returns a classification pipeline."""
    try:
        token = st.secrets.get("HF_TOKEN", None)
    except StreamlitSecretNotFoundError:
        token = None
    return pipeline(
        "text-classification", model=model_id, tokenizer=model_id,
        revision=revision or None, token=token, device="cpu",
        model_kwargs={"low_cpu_mem_usage": False},
    )


def main() -> None:
    """Render and run the application; takes no parameters and returns None."""
    print(f"Submission version: {PATCH}", flush=True)
    st.set_page_config(page_title="Web-Attack Detection", page_icon="🛡️", layout="centered")
    st.title("Web-Attack Detection")
    st.caption(f"Student ID: {CONFIG['student_id'] or '______'} · {PATCH}")
    st.info("Teaching prototype only — this application is not a production security control.")
    st.write("Paste an HTTP request, URL path, query string or log-like text to classify it.")
    with st.form("detect"):
        text = st.text_area("Request or log text", height=160)
        submitted = st.form_submit_button("Detect", type="primary")
    if not submitted:
        return
    try:
        cleaned = validate_text(text, CONFIG["max_input_chars"])
        if not CONFIG["model_id"]:
            raise ValueError("The fine-tuned Hub model has not yet been configured.")
        detector = load_detector(CONFIG["model_id"], CONFIG["model_revision"])
        prediction = detector(cleaned, truncation=True, max_length=CONFIG["max_length"])[0]
        label = prediction["label"]
        if label not in LABEL_NAMES:
            raise ValueError("The model label mapping is invalid; contact the app owner.")
    except ValueError as error:
        st.warning(str(error))
        return
    except (OSError, RuntimeError, KeyError):
        st.error("The detector could not be loaded or run. Please retry later; the owner should check the Hub model and Cloud configuration.")
        return
    st.subheader(LABEL_NAMES[label])
    st.metric("Model confidence", f"{prediction['score']:.2%}")
    st.write("Suggested action: review this request with your security team." if label == "payload" else "Suggested action: continue normal review; this prediction does not guarantee safety.")
    st.caption(f"The model reads at most {CONFIG['max_length']} tokens, using the same prefix truncation as training. Confidence is a model score, not a calibrated guarantee.")
    st.caption(f"Fine-tuned model: {CONFIG['model_id']}")


if __name__ == "__main__":
    main()
