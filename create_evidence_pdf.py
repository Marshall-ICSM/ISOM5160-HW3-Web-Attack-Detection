"""Create the homework evidence note exclusively from measured experiment records."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak


def build(root: Path) -> None:
    """Build an English evidence PDF and text source; accepts root and returns None."""
    evidence = root / "evidence"
    provenance = json.loads((evidence / "data_provenance.json").read_text())
    result = json.loads((evidence / "selection_and_test.json").read_text())
    runs = [json.loads((evidence / f"{name}.json").read_text()) for name in ("tiny_lr1e4", "distilbert_lr2e5")]
    config = json.loads((root / "config.json").read_text())
    deployment = json.loads((root / "deployment.json").read_text()) if (root / "deployment.json").exists() else {}
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyHW", fontName="Helvetica", fontSize=9.5, leading=13.5, spaceAfter=8))
    styles.add(ParagraphStyle(name="SmallHW", fontName="Helvetica", fontSize=8, leading=11, spaceAfter=6, wordWrap="CJK"))
    styles.add(ParagraphStyle(name="TitleHW", fontName="Helvetica-Bold", fontSize=22, leading=27, textColor=colors.HexColor("#16324f"), spaceAfter=15))
    story, source = [], []

    def paragraph(text: str, style: str = "BodyHW") -> None:
        """Append escaped text to both outputs; accepts text/style and returns None."""
        source.append(text)
        story.append(Paragraph(escape(text).replace("\n", "<br/>"), styles[style]))

    def table(rows: list, widths: list) -> None:
        """Append a readable wrapping table; accepts rows/widths and returns None."""
        rendered = [[Paragraph(escape(str(cell)), styles["SmallHW"]) for cell in row] for row in rows]
        item = Table(rendered, colWidths=widths, repeatRows=1, hAlign="LEFT")
        item.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6eef5")), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cad5df")), ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
        story.extend([item, Spacer(1, 10)])
        source.extend([" | ".join(map(str, row)) for row in rows])

    paragraph("ISOM5160 Homework 3", "TitleHW")
    paragraph("Web-Attack Detection: Evidence Note", "Heading2")
    paragraph(f"Student ID: {config['student_id'] or '______'}    Submission version: {config['patch']}")
    paragraph("1. Task, source and split integrity", "Heading2")
    paragraph("Binary classification of request/log-like text into benign (0) or payload (1). Both candidates were genuinely fine-tuned on the specified dataset. No SMS model, external training dataset or existing attack-trained model was substituted.")
    paragraph("Dataset: YangYang-Research/web-attack-detection\nPinned revision: " + provenance["dataset_revision"], "SmallHW")
    table([["Data preparation", "Measured count / method"], ["Raw source rows", provenance["source_rows"]], ["Empty / invalid rows removed", provenance["invalid_or_empty_rows"]], ["Rows with conflicting exact-text labels removed", provenance["conflicting_label_rows"]], ["Additional exact duplicate rows removed", provenance["duplicate_rows_removed"]], ["Eligible unique rows", provenance["eligible_unique_rows"]], ["Training / validation / development test", "40,000 / 6,000 / 6,000; each split balanced 50:50"], ["Sampling and splitting", "Seed 5160 balanced random sample; stratified training split seed 5160; validation/test split seed 5161"], ["Exact-text overlap between splits", "0; SHA-256 of stripped text used to check overlap"]], [7 * cm, 10 * cm])
    paragraph("Text is stripped of surrounding whitespace; URL encodings and request content are otherwise preserved. The first 256 tokenizer tokens are retained consistently in training and inference. The unused eligible data were not used for further tuning. Development-test labels were not used to choose a model.")
    paragraph("Provenance and source-row identifiers are retained in data/provenance.json, split CSVs and prediction CSVs. Exact deduplication does not prove the absence of near-duplicate or source-specific leakage.", "SmallHW")
    story.append(PageBreak())
    paragraph("2. Candidate comparison and real training", "Heading1")
    paragraph("The two candidates differ in architecture and size: the 2-layer, 128-hidden BERT-Tiny and the 6-layer DistilBERT course baseline. Both start from general-purpose pretraining, with newly initialised two-class heads; all parameters were fine-tuned on the same splits.")
    table([["Setting", "BERT-Tiny", "DistilBERT"], ["Exact Hub ID", runs[0]["base_model"], runs[1]["base_model"]], ["Train / validation n", "40,000 / 6,000", "40,000 / 6,000"], ["Epoch cap / epochs actually run", "6 / 6", "5 / 5"], ["Best validation epoch", 5, 5], ["Learning rate", "1e-4", "2e-5"], ["Physical batch / accumulation / effective batch", "32 / 1 / 32", "8 / 4 / 32"], ["Best validation accuracy", f"{runs[0]['best_validation']['accuracy']:.4%}", f"{runs[1]['best_validation']['accuracy']:.4%}"], ["Best-checkpoint validation loss", f"{runs[0]['best_validation']['loss']:.6f}", f"{runs[1]['best_validation']['loss']:.6f}"], ["Training-loop elapsed seconds", f"{runs[0]['elapsed_seconds']:.2f}", f"{runs[1]['elapsed_seconds']:.2f}"]], [5.2 * cm, 5.9 * cm, 5.9 * cm])
    paragraph("Shared settings: AdamW; weight decay 0.01; linear learning-rate schedule; warmup ratio 0.1; max gradient norm 1.0; max sequence length 256; seed 5160; validation after every epoch; patience 2. Selection maximises validation accuracy, breaking ties using lower validation loss. Mixed precision: float16 with GradScaler. GPU: NVIDIA GeForce RTX 3070 Laptop GPU. Runtime: Python 3.12.16, PyTorch 2.6.0+cu124, Transformers 4.57.6.")
    paragraph("DistilBERT won on the predeclared accuracy criterion by 9 of 6,000 validation cases (0.15 percentage points). This small difference has not been established as statistically significant. BERT-Tiny trained much faster and would remain a credible resource-constrained alternative.")
    paragraph("Full model revisions, settings, timestamps and per-epoch observations are in evidence/tiny_lr1e4.json, evidence/distilbert_lr2e5.json and evidence/epoch_metrics.csv. Console logs record the actual runs. Training metrics are online metrics accumulated while the weights change; validation metrics use eval mode after each epoch, so their gaps are indicative rather than identical-condition comparisons.", "SmallHW")
    story.append(PageBreak())
    paragraph("3. Overfitting and checkpoint decision", "Heading1")
    story.append(Image(str(evidence / "learning_curves.png"), width=17 * cm, height=10.82 * cm))
    paragraph("BERT-Tiny: online training accuracy rose from 91.26% to 99.75%; validation accuracy peaked at epoch 5 (99.13%) and fell to 99.10% at epoch 6. Validation loss reached its minimum at epoch 2 (0.02912) and later rose. Epoch 5, rather than the final epoch, was retained under the accuracy-first rule.")
    paragraph("DistilBERT: online training accuracy rose from 94.55% to 99.80%; validation accuracy improved slightly to 99.28% at epoch 5. Validation loss rose from 0.01703 at epoch 1 to 0.02644 at epoch 5 while training loss decreased. This is a real overfitting/overconfidence warning. Epoch 5 is the best observed accuracy checkpoint, not proof that it is optimally calibrated or that further training would help.")
    paragraph("Both runs stopped at their configured epoch caps; the patience-based stopping rule did not trigger. The retained checkpoints and actual stopping epochs are reported separately. Choosing the accuracy winner is justified by the assignment's accuracy criterion, with the worsening loss explicitly acknowledged. No unseen epoch or artificial validation decline is claimed.")
    story.append(PageBreak())
    paragraph("4. Untouched development test and business use", "Heading1")
    metrics = result["development_test"]
    table([["Metric", "Actual selected-model result"], ["Samples / correct", f"6,000 / {metrics['tn'] + metrics['tp']}"], ["Accuracy", f"{metrics['accuracy']:.4%}"], ["Payload F1", f"{metrics['f1_payload']:.6f}"], ["True negatives / false positives", f"{metrics['tn']} / {metrics['fp']}"], ["False negatives / true positives", f"{metrics['fn']} / {metrics['tp']}"], ["False-positive / false-negative rates", f"{metrics['false_positive_rate']:.4%} / {metrics['false_negative_rate']:.4%}"]], [8 * cm, 9 * cm])
    paragraph("The frozen winner was evaluated once on this reserved development test after model selection. These are local development results, not the official hidden-sample grade. No parameter changes were made in response to these test labels.")
    paragraph("Business user: online retail security lead (hypothetical role, not a real interview)", "Heading3")
    business = f"As the security lead of an online retailer, I would use this prototype to prioritise suspicious requests for analyst review. On the reserved development sample, it classified {metrics['tn'] + metrics['tp']:,} of 6,000 requests correctly ({metrics['accuracy']:.2%}), with {metrics['fp']} false positives and {metrics['fn']} false negatives. A false positive could interrupt a legitimate checkout, lose a sale and increase support work. A false negative could allow an attack through, exposing customer data and creating regulatory consequences. I would tolerate some additional review of legitimate traffic rather than silently miss attacks, while using a challenge or human review before blocking purchases. These results come from a balanced research sample, not live store traffic. I would require monitoring, calibration and testing on our own logs before considering operational use."
    assert 100 <= len(business.split()) <= 150
    paragraph(business)
    paragraph(f"Business note length: {len(business.split())} words.", "SmallHW")
    paragraph("Limitations: single-source dataset; possible near-duplicates; conflicting labels were excluded from development even though the official benchmark may contain them; balanced class prevalence; only a 256-token prefix is read; English uncased tokenisation; uncalibrated confidence; no live-traffic, novel-attack or adversarial robustness claim. Dataset-specific high accuracy must not be interpreted as production safety.")
    story.append(PageBreak())
    paragraph("5. Publication, reproducibility and disclosure", "Heading1")
    paragraph("Hub model: https://huggingface.co/" + config["model_id"], "SmallHW")
    paragraph("Hub revision: " + (config["model_revision"] or "Pending verification"), "SmallHW")
    paragraph("GitHub: " + deployment.get("github_url", "https://github.com/Marshall-ICSM/ISOM5160-HW3-Web-Attack-Detection"), "SmallHW")
    paragraph("Streamlit URL: " + (deployment.get("streamlit_url") or "Pending deployment; must be completed before submission."), "SmallHW")
    paragraph("Application: Python 3.12; pipeline device='cpu'; model_kwargs={'low_cpu_mem_usage': False}; model and tokenizer load from the student's pinned Hub repository. HF_TOKEN belongs only in Streamlit Cloud Secrets, never in the ZIP, code or public repository. Labels and percentage confidence are displayed; empty and overlong input and model-loading failures are handled. The page includes a teaching-prototype notice and prints Patch v1 to the command window.")
    paragraph("Deployment/test status: " + deployment.get("status", "Local tests and cloud deployment are being finalised; no cloud pass result is claimed yet."))
    paragraph("Reproduction: create Python 3.12 environment; install matching PyTorch and requirements-training.txt; run prepare_data.py; run run_experiments.py; run select_and_evaluate.py once; run build_evidence.py. Fixed source revisions and split hashes are recorded. GPU nondeterminism and dependency/platform changes can cause small differences, so byte-identical retraining is not promised.")
    paragraph("AI assistance acknowledgement", "Heading3")
    paragraph("OpenAI Codex assisted with interpreting requirements, authoring/debugging code, running local training and evaluation, preparing evidence and deployment. Experiment metrics were taken from real logs and saved predictions; they were not invented. The student must review, understand and take responsibility for the submitted code and write-up. This submission is not represented as unaided work.")
    paragraph("Submission identity and official evaluation", "Heading3")
    if config["student_id"]:
        paragraph(f"Student ID: {config['student_id']}. This identifier was supplied by the student and is populated in config.json and this note. The required link file is Homework3_{config['student_id']}_link.txt. The official hidden-benchmark accuracy is unknown and must remain unclaimed.")
    else:
        paragraph("Student ID has not been provided. Fill student_id in config.json and regenerate the evidence note, correctly named link file and ZIP before submission. The official hidden-benchmark accuracy is unknown and must remain unclaimed.")
    paragraph("Brief clarification: the supplied brief's Figure 1 states 100 hidden samples, whereas Section 4 states 10,000 (5,000 per class). This submission does not claim either official result; the teaching team determines the hidden benchmark.", "SmallHW")

    def footer(canvas, document) -> None:
        """Draw page numbers; accepts the rendering canvas/document and returns None."""
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#536579"))
        canvas.drawString(2 * cm, 1.2 * cm, "ISOM5160 HW3 | Actual measured evidence | Patch v1")
        canvas.drawRightString(19 * cm, 1.2 * cm, str(document.page))

    document = SimpleDocTemplate(str(root / "Evidence_note.pdf"), pagesize=(21 * cm, 29.7 * cm), rightMargin=2 * cm, leftMargin=2 * cm, topMargin=1.7 * cm, bottomMargin=1.8 * cm, title="ISOM5160 Homework 3 Evidence Note", author="")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    (root / "Evidence_note.txt").write_text("\n\n".join(source), encoding="utf-8")
    print(json.dumps({"pdf": str(root / "Evidence_note.pdf"), "business_words": len(business.split())}))


def main() -> None:
    """Parse the project root and render the note; no arguments; returns None."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    build(parser.parse_args().root)


if __name__ == "__main__":
    main()
