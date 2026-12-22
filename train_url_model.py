"""Reproducible PhiUSIIL lexical URL training. No dataset URLs are visited."""
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
  average_precision_score,roc_auc_score,confusion_matrix,precision_recall_curve)
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits
from scamshield.url_ml import directories,feature_row,FEATURES,DATA_URL,DATA_CITATION

SEED=42
def get_dataset():
    d,_=directories();d.mkdir(parents=True,exist_ok=True)
    p=d/"phiusiil.csv"
    if not p.exists():
        print("Downloading the official UCI dataset (~15 MB compressed)...",flush=True)
        with urlopen(DATA_URL,timeout=90) as response: raw=response.read(25*1024*1024+1)
        if len(raw)>25*1024*1024:raise RuntimeError("Unexpectedly large dataset archive.")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            member=next(x for x in z.infolist() if x.filename.endswith(".csv"))
            if member.file_size>100*1024*1024:raise RuntimeError("Unexpected dataset size.")
            p.write_bytes(z.read(member))
    return p

def load_data(path):
    data=pd.read_csv(path,usecols=["URL","label"],dtype={"URL":"string"})
    raw=len(data)
    data=data.dropna().copy()
    # UCI label 0 = phishing, 1 = legitimate.
    data=data[data.label.isin([0,1])]
    labels=1-data.label.astype("int8")
    rows={}
    conflicting=set()
    invalid=0
    for raw_url,y in zip(data.URL,labels):
        try: feat,group,normalized=feature_row(raw_url)
        except Exception:invalid+=1;continue
        if normalized in rows:
            if rows[normalized][1]!=int(y):conflicting.add(normalized)
            continue
        rows[normalized]=(feat,int(y),group)
    for key in conflicting:rows.pop(key,None)
    x=np.stack([r[0] for r in rows.values()])
    y=np.array([r[1] for r in rows.values()],dtype=np.int8)
    groups=np.array([r[2] for r in rows.values()],dtype=object)
    return x,y,groups,{"raw_rows":raw,"usable_rows":len(y),"invalid_urls":invalid,"removed_rows":raw-len(y),"phishing":int(y.sum()),"legitimate":int((1-y).sum())}

def split_groups(y,groups):
    n=len(y)
    tr,remaining=next(GroupShuffleSplit(n_splits=1,test_size=.30,random_state=SEED).split(np.zeros(n),y,groups))
    va_rel,te_rel=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1).split(np.zeros(len(remaining)),y[remaining],groups[remaining]))
    va,te=remaining[va_rel],remaining[te_rel]
    for a,b in [(tr,va),(tr,te),(va,te)]:assert not set(groups[a])&set(groups[b])
    assert all(len(set(y[i]))==2 for i in (tr,va,te))
    return tr,va,te

def threshold_on_validation(y,s):
    p,r,t=precision_recall_curve(y,s)
    f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    return float(t[int(np.argmax(f))])

def metrics(y,score,t):
    pred=(score>=t).astype(int)
    return {"accuracy":float(accuracy_score(y,pred)),"precision":float(precision_score(y,pred,zero_division=0)),
     "recall":float(recall_score(y,pred,zero_division=0)),"f1":float(f1_score(y,pred,zero_division=0)),
     "roc_auc":float(roc_auc_score(y,score)),"average_precision":float(average_precision_score(y,score)),
     "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def main():
    started=time.time();path=get_dataset()
    print("Preparing lexical features from URL strings only. This may take a few minutes...",flush=True)
    x,y,g,summary=load_data(path)
    tr,va,te=split_groups(y,g)
    print("Dataset:",summary,"split sizes:",len(tr),len(va),len(te),flush=True)
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=300,class_weight="balanced",random_state=SEED))
    advanced=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=31,learning_rate=.10,l2_regularization=1.0,random_state=SEED,early_stopping=False)
    models={"Logistic Regression":baseline,"Histogram Gradient Boosting":advanced}
    evaluations={}
    with threadpool_limits(limits=4):
        for name,model in models.items():
            print("Training",name,flush=True)
            model.fit(x[tr],y[tr])
            val_score=model.predict_proba(x[va])[:,1]
            threshold=threshold_on_validation(y[va],val_score)
            val=metrics(y[va],val_score,threshold)
            # Model selection uses validation data; test data is only used for reporting.
            evaluations[name]={"threshold":threshold,"validation":val}
        selected=max(evaluations,key=lambda name:evaluations[name]["validation"]["f1"])
        for name,model in models.items():
            score=model.predict_proba(x[te])[:,1]
            evaluations[name]["test"]=metrics(y[te],score,evaluations[name]["threshold"])
            print(name,"test F1",evaluations[name]["test"]["f1"],flush=True)
        rng=np.random.default_rng(SEED)
        sample=rng.choice(va,size=min(3000,len(va)),replace=False)
        im=permutation_importance(models[selected],x[sample],y[sample],scoring="average_precision",n_repeats=2,random_state=SEED,n_jobs=1)
    _,directory=directories();directory.mkdir(parents=True,exist_ok=True)
    artifact=directory/"model.joblib"
    joblib.dump(models[selected],artifact,compress=3)
    with artifact.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
    with path.open("rb") as f:dataset_sha=hashlib.file_digest(f,"sha256").hexdigest()
    report={"dataset":summary,"source":DATA_CITATION,"dataset_sha256":dataset_sha,
      "split":{"strategy":"Registered-domain grouped 70/15/15 (group proportions, not exact row proportions)","seed":SEED,
        **{k:{"rows":len(i),"domains":len(set(g[i])),"phishing":int(y[i].sum()),"legitimate":int(len(i)-y[i].sum())} for k,i in [("train",tr),("validation",va),("test",te)]}},
      "models":evaluations,"selected_model":selected,"threshold":evaluations[selected]["threshold"],
      "feature_names":FEATURES,"feature_importance":[{"feature":FEATURES[i],"importance":float(im.importances_mean[i])} for i in np.argsort(im.importances_mean)[::-1]],
      "model_sha256":sha,"elapsed_seconds":round(time.time()-started,2)}
    tmp=directory/"manifest.tmp";tmp.write_text(json.dumps(report,indent=2),encoding="utf-8");tmp.replace(directory/"manifest.json")
    print("SUCCESS: Phishing URL research model trained.",directory,flush=True)
    print(json.dumps(report["models"],indent=2),flush=True)

if __name__=="__main__":main()
