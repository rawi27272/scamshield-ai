# ScamShield AI 1.4 — cross-lingual spam screening research

## What's new
* Frozen pretrained sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 encoder (Apache-2.0). The 12-layer BERT-style Transformer generates a 384-dimensional embedding using masked mean pooling and L2 normalization. Source: https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
* Official FP32 SafeTensors model (~471 MB) and tokenizer (~9 MB), pinned repository revision and checked SHA-256 digests. The new multilingual encoder uses fixed-architecture NumPy/SciPy inference, not ONNX Runtime, PyTorch, a remote model service, a Hub SDK, or custom remote executable code. The previous ONNX multilingual experiment was not released because runtime telemetry blocked its validation; the existing v1.3 OCR and speech modules are unchanged.
* Logistic Regression linear head learns from the normalized English UCI SMS corpus. Encoder weights remain frozen (transfer learning as feature extraction, not fine-tuning or training a Transformer from scratch). Compare with TF-IDF Logistic Regression on the same train/validation/test split.
* Separate Multilingual AI page shows actual scores and English benchmark metrics. The existing English SMS, OCR, audio/video and URL scanners keep their behavior. The new page does not write input text or score to the research database. All model computation is local to the running application server. On a hosted deployment, input travels to that server.
* GitHub link may be added to the About page if the developer profile GitHub field is blank.

## Setup on Windows
Run from scamshield-ai. Keep the current virtual environment. Stop the Streamlit server first.
1. Apply the update from the extracted ZIP.
2. python -m pip install -r requirements.txt
3. python prepare_multilingual.py (downloads ~480 MB total, no login).
4. python train_multilingual.py --smoke (small actual encoder/classifier sanity check; no benchmark claim).
5. python train_multilingual.py (CPU; may take tens of minutes or longer; resume with the same command if interrupted).
6. python -m unittest discover -s tests -v
7. python -m streamlit run app.py

Use .\.venv\Scripts\python.exe instead of python if the virtual environment is not active. On Windows the weights and classifier are saved under D:/ScamShield_Research/models/ when the existing research directory is present, otherwise under runtime/models (Git ignored). Override with SCAMSHIELD_RESEARCH_DIR. Never commit the model weights or sensitive raw datasets. No GPU or paid AI API needed. CPU processing time depends on machine and message length. The public benchmark embedding cache and progress JSON support restart after interruption. The cache is saved beside the local classifier; do not commit it.

## Method
UCI SMS Spam Collection (see data/SOURCE.md): 5,574 original records, 5,135 usable after normalized duplicates and conflicting labels are removed. Stratified split with seed 42: 3,286 train, 822 validation, 1,027 held-out test.
Fixed threshold 0.5, same partitions for both models, no fitting on validation or test rows. The pre-trained encoder is frozen. Record actual accuracy, precision, recall, F1, ROC-AUC, average precision, confusion matrix, dataset and source weight checksums. Classifier is saved as JSON weights/intercept; no pickle.
The Transformer is capped at 128 tokens; a longer message may be truncated. Scores are not calibrated fraud probabilities. This is spam/ham screening, not fraud adjudication. Accuracy is benchmark-specific; English UCI SMS results do not establish Hindi, Hinglish, other language, current scam, or cross-dataset performance. Exact normalized deduplication cannot rule out near-duplicate templates or pretrained training-data overlap. The semantic model might perform worse than TF-IDF on this dataset.

## Independent multilingual evaluation
For research, obtain authorized, independently labeled current SMS examples (do not use private messages without permission), with clear license and provenance. Keep a separate UTF-8 CSV with columns text,label,language, using labels ham/spam. Do not train or tune on this file.
Run:
python evaluate_multilingual.py "D:/ScamShield_Research/datasets/independent_messages.csv" --source "Dataset citation and acquisition method"
This removes exact normalized duplicates and English benchmark overlap and reports per-language metrics when both classes are present. It does not save raw messages. Do not claim cross-lingual accuracy without independently collected representative test data and documented label quality. Keep this dataset out of Git and do not post it in chat.

Reference: Reimers & Gurevych, Sentence-BERT (2019), https://arxiv.org/abs/1908.10084. Model-specific card linked above.
