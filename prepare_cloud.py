"""Export the user's own public-benchmark artifacts, not private input or large models."""
from pathlib import Path
import hashlib
import json
import math
import shutil
import sys

ROOT = Path(__file__).resolve().parent

def read_json(path, limit=250_000):
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"Missing or oversized artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def copy_json(data, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

def prepare():
    from scamshield import url_ml, multilingual
    from scamshield.rag import load_source
    url_source = url_ml.directories()[1]
    manifest = read_json(url_source / "manifest.json")
    model = url_source / "model.joblib"
    if manifest.get("feature_names") != url_ml.FEATURES or not model.is_file() or model.stat().st_size > 2_000_000:
        raise ValueError("URL model missing or incompatible. Run train_url_model.py first.")
    with model.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest.get("model_sha256"):
            raise ValueError("URL model checksum mismatch. Use only your own model from train_url_model.py.")
    url_meta = {k: manifest[k] for k in (
        "dataset","source","dataset_sha256","split","models","selected_model",
        "threshold","feature_names","feature_importance","model_sha256","elapsed_seconds")}
    study = read_json(multilingual.classifier_dir() / "study.json")
    if study.get("encoder_sha256") != multilingual.ENCODER_FILES["model.safetensors"][1]:
        raise ValueError("Multilingual study is incompatible. Use your own completed training study.")
    weights = study["weights"]
    if len(weights) != 384 or not all(math.isfinite(x) for x in weights) or not math.isfinite(study["intercept"]):
        raise ValueError("Invalid multilingual classifier weights.")
    multi_meta = {k: study[k] for k in (
        "encoder","encoder_revision","backend","encoder_sha256","tokenizer_sha256","dataset_sha256",
        "dataset","metrics","threshold","training_scope","language_scope","trained_utc","elapsed_seconds")}
    # Persist aggregate metrics only, not the classifier head (live transformer is local-only).
    _, kb_sha = load_source()
    rag_path = ROOT / "runtime" / "rag_eval_lexical.json"
    retrieval = read_json(rag_path) if rag_path.is_file() else None
    if retrieval is not None and retrieval.get("kb_sha256") != kb_sha:
        raise ValueError("RAG evaluation predates the current knowledge base; run evaluate_rag.py again.")
    if retrieval:
        retrieval = {k: retrieval[k] for k in ("scope","method","kb_sha256","overall","by_language")}
    dest = ROOT / "cloud_assets"
    url_dir = dest / "models" / "phishing-url"
    copy_json(url_meta, url_dir / "manifest.json")
    shutil.copyfile(model, url_dir / "model.joblib")
    copy_json(multi_meta, dest / "models" / "multilingual-spam" / "study.json")
    if retrieval:
        copy_json(retrieval, dest / "rag_eval_lexical.json")
    for f in sorted(dest.rglob("*")):
        if f.is_file():
            print(f.relative_to(ROOT), f.stat().st_size, "bytes")
    print("SUCCESS: Cloud assets prepared. No private database, raw URL dataset, large encoder, Ollama or speech model exported.")

if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"STOP: {exc}")
