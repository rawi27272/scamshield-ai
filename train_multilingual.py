"""Train a linear head over frozen multilingual embeddings; evaluate on held-out English SMS."""
import argparse
import json
import time
from datetime import datetime, timezone
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from scamshield.model import load_data, pipeline, SEED, DATA
from scamshield.multilingual import (encoder_ready, classifier_dir, embed, ENCODER_FILES,
                                     MODEL_REPO, REVISION, sha256, predict_embedding)
def splits(labels):
    labels=np.asarray(labels)
    trainval,test=train_test_split(np.arange(len(labels)),test_size=.2,random_state=SEED,stratify=labels)
    train,val=train_test_split(trainval,test_size=.2,random_state=SEED,stratify=labels[trainval])
    return train,val,test
def measure(y,p):
    pred=np.asarray(p)>=.5
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
            "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
            "roc_auc":float(roc_auc_score(y,p)),"average_precision":float(average_precision_score(y,p)),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def atomic_json(path,data):
    part=path.with_suffix(path.suffix+".part")
    part.write_text(json.dumps(data,indent=2),encoding="utf-8")
    part.replace(path)

def cached_embeddings(texts):
    """Checkpoint after each chunk; stored only for the public training corpus."""
    dest=classifier_dir();dest.mkdir(parents=True,exist_ok=True)
    array_path=dest/"embeddings-cache.npy"
    state_path=dest/"embeddings-progress.json"
    signature={"dataset_sha256":sha256(DATA),"encoder_sha256":ENCODER_FILES["model.safetensors"][1],"tokenizer_sha256":ENCODER_FILES["tokenizer.json"][1],"rows":len(texts),"preprocessing":"model.clean-v1;fp32-numpy;128tokens;384dim"}
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    done=0
    features=None
    try:
        state=json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("signature")==signature:
            candidate=np.load(array_path,mmap_mode="r+",allow_pickle=False)
            if candidate.shape==(len(texts),384) and candidate.dtype==np.float32 and 0<=state["done"]<=len(texts):
                features=candidate;done=int(state["done"])
    except (OSError,ValueError,KeyError,TypeError):pass
    if features is None:
        features=np.lib.format.open_memmap(array_path,mode="w+",dtype=np.float32,shape=(len(texts),384))
        atomic_json(state_path,{"signature":signature,"done":0})
    if done:print(f"Resuming cached embeddings at {done:,}/{len(texts):,}",flush=True)
    while done<len(texts):
        idx=order[done:done+120]
        features[idx]=embed([texts[i] for i in idx])
        features.flush()
        done+=len(idx)
        atomic_json(state_path,{"signature":signature,"done":done})
        print(f"Embeddings: {done:,}/{len(texts):,}",flush=True)
    return features

def smoke():
    """Tiny genuine end-to-end pipeline check, not an evaluation result."""
    if not encoder_ready():raise SystemExit("Run prepare_multilingual.py first.")
    x,y,_=load_data();y=np.asarray(y)
    tr,_,te=splits(y)
    def pick(idx,n):
        # Balanced deterministic probe of shorter messages, independent train/test indices.
        return np.array([i for label in (0,1) for i in sorted((j for j in idx if y[j]==label),key=lambda j:abs(len(x[j])-50))[:n]])
    train_idx,test_idx=pick(tr,8),pick(te,4)
    tr_x=embed([x[i] for i in train_idx]);te_x=embed([x[i] for i in test_idx])
    head=LogisticRegression(C=10,max_iter=1000,class_weight="balanced",random_state=SEED).fit(tr_x,y[train_idx])
    meta={"weights":head.coef_[0].tolist(),"intercept":float(head.intercept_[0])}
    p=np.array([predict_embedding(row,meta) for row in te_x])
    np.testing.assert_allclose(p,head.predict_proba(te_x)[:,1],atol=1e-6)
    assert np.isfinite(p).all()
    print("SUCCESS: actual encoder + classifier fit + held-out prediction + JSON parity smoke test (24 messages; no accuracy claim; no trained artifact saved).",flush=True)

def train():
    start=time.monotonic()
    if not encoder_ready():raise SystemExit("Run prepare_multilingual.py first.")
    x,y,d=load_data();y=np.array(y)
    tr,va,te=splits(y)
    print("Dataset:",d, "split sizes:",len(tr),len(va),len(te),flush=True)
    # Encode one batch at a time; the frozen encoder is independent of all labels.
    print("Extracting 384-dimensional embeddings (CPU). This can take several minutes.",flush=True)
    features=cached_embeddings(x)
    if features.shape!=(len(x),384) or not np.isfinite(features).all():raise RuntimeError("Invalid embeddings")
    head=LogisticRegression(C=10,max_iter=1000,class_weight="balanced",random_state=SEED)
    head.fit(features[tr],y[tr])
    base=pipeline(LogisticRegression(max_iter=1000,class_weight="balanced",random_state=SEED))
    base.fit([x[i] for i in tr],y[tr])
    metrics={}
    for name,model,samples in (("MiniLM + Logistic Regression",head,features),("TF-IDF + Logistic Regression",base,x)):
        metrics[name]={}
        for split,idx in (("validation",va),("test",te)):
            data=samples[idx] if isinstance(samples,np.ndarray) else [samples[i] for i in idx]
            metrics[name][split]=measure(y[idx],model.predict_proba(data)[:,1])
    d.update(train_rows=len(tr),validation_rows=len(va),test_rows=len(te),seed=SEED)
    meta={"encoder":MODEL_REPO,"encoder_revision":REVISION,"backend":"NumPy FP32 local BERT forward; SafeTensors weights","encoder_sha256":ENCODER_FILES["model.safetensors"][1],"tokenizer_sha256":ENCODER_FILES["tokenizer.json"][1],
          "dataset_sha256":sha256(DATA),"dataset":d,"metrics":metrics,"threshold":.5,
          "weights":head.coef_[0].tolist(),"intercept":float(head.intercept_[0]),
          "training_scope":"Frozen encoder; train linear head on normalized English UCI SMS spam/ham labels.",
          "language_scope":"Hindi and Hinglish cross-lingual transfer is experimental and not benchmarked here.",
          "trained_utc":datetime.now(timezone.utc).isoformat(),"elapsed_seconds":round(time.monotonic()-start,1)}
    if abs(predict_embedding(features[te[0]],meta)-head.predict_proba(features[te[:1]])[0,1])>1e-6:raise RuntimeError("Local model parity check failed")
    dest=classifier_dir();dest.mkdir(parents=True,exist_ok=True)
    atomic_json(dest/"study.json",meta)
    print(json.dumps(metrics,indent=2),flush=True)
    print("SUCCESS: Multilingual spam-screening research classifier trained.",dest,flush=True)
    print("Benchmark scope: English SMS; Hindi/Hinglish accuracy not established.",flush=True)
if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true",help="Validate a tiny genuine pipeline without saving research metrics")
    args=parser.parse_args()
    smoke() if args.smoke else train()
