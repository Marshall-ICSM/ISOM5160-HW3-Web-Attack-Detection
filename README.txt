ISOM5160 Homework 3 - Web-Attack Detection
Patch v1 | Python 3.12

This work contains actual fine-tuning of BERT-Tiny and DistilBERT on
YangYang-Research/web-attack-detection. DistilBERT epoch 5 was selected using
validation accuracy: 99.2833% on 6,000 rows. The untouched development test
measured 99.5333% (5,972/6,000), with 16 false positives and 12 false negatives.
These are development results, not the teaching team's hidden benchmark.

APP
  python -m pip install -r requirements.txt
  python -m streamlit run app.py
The application loads the trained model and tokenizer from the pinned Hub
repository in config.json. No local weights are used by app.py.
Hub: https://huggingface.co/Marshall136/ISOM5160-HW3-Web-Attack-Detector
GitHub: https://github.com/Marshall-ICSM/ISOM5160-HW3-Web-Attack-Detection
The public Streamlit URL is recorded in Homework3_21316115_link.txt.
Cloud settings: Python 3.12, pipeline device='cpu', low_cpu_mem_usage=False.
HF_TOKEN belongs only in Cloud Secrets; never commit it.

REPRODUCTION
Use Python 3.12 and install requirements-training.txt plus PyTorch 2.6.0.
Actual Windows training used CUDA 12.4 torch 2.6.0+cu124 on RTX 3070 Laptop.
  python prepare_data.py
  python run_experiments.py
  python select_and_evaluate.py
Run the last command once, after validation-based selection. It deliberately
refuses to overwrite a previous development-test record.
To train again, use a separate clean working directory; preserve the submitted
run directories and evidence. New runs can differ slightly due to GPU numerical
nondeterminism. Reproduction does not promise byte-identical weights.

EVIDENCE
Evidence_note.pdf is the readable report; Evidence_note.txt is the text copy.
evidence/ contains actual logs, epoch metrics, split provenance, learning curves,
per-row predictions and local/Cloud checks. models/final retains the local model.
The submitted ZIP need not contain the large weights, because they are on Hub.
  python -m pip install -r requirements-evidence.txt
  python create_evidence_pdf.py --root .

STUDENT ID
21316115 (read from the student's Student_ID.txt).
The application configuration, evidence note and link/ZIP filenames use this ID.
Submit Homework3_21316115.zip on Canvas. The older placeholder/DRAFT archives are obsolete.

INTEGRITY AND LIMITATIONS
OpenAI Codex assisted with code, real experiment execution, evidence preparation
and deployment. The student must review and understand all submitted work.
No fabricated metrics or official hidden score is claimed. This is a teaching
prototype, not a production security control. Full limitations and the actual
overfitting/checkpoint decisions are in Evidence_note.pdf.
