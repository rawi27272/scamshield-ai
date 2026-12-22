from pathlib import Path
import re
from collections import Counter
from functools import lru_cache
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "SMSSpamCollection"
SEED = 42
MAX_LENGTH = 10000

def clean(text):
    text = str(text).lower()
    text = re.sub(r"(?:https?://|www\.)\S+", " urltoken ", text)
    text = re.sub(r"\b[^\s@]+@[^\s@]+\.[^\s@]+", " emailtoken ", text)
    text = re.sub(r"\b\d[\d\s().-]{7,}\d\b", " longnumber ", text)
    text = re.sub(r"\d+", " numtoken ", text)
    return " ".join(text.split())

def load_data(path=DATA):
    records = {}
    total = 0
    conflicts = set()
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "\t" not in line:
            continue
        label, message = line.split("\t", 1)
        if label not in {"ham", "spam"}:
            continue
        total += 1
        t = clean(message)
        if not t:
            continue
        y = int(label == "spam")
        if t in records and records[t] != y:
            conflicts.add(t)
        records[t] = y
    for t in conflicts:
        records.pop(t, None)
    texts, labels = list(records), list(records.values())
    return texts, labels, {"original_rows": total, "clean_unique_rows": len(texts), "removed_rows": total-len(texts), "ham": labels.count(0), "spam": labels.count(1)}

def pipeline(estimator):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1,2), min_df=2, sublinear_tf=True, max_features=40000, strip_accents="unicode")), ("classifier",estimator)])

@lru_cache(maxsize=1)
def train_models():
    x, y, summary = load_data()
    x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=.2,random_state=SEED,stratify=y)
    summary.update(train_rows=len(x_train), test_rows=len(x_test), seed=SEED)
    methods = {
        "Logistic regression": LogisticRegression(max_iter=1000, class_weight="balanced",random_state=SEED),
        "Multinomial Naive Bayes": MultinomialNB(alpha=.5),
        "Linear SVM": LinearSVC(class_weight="balanced",random_state=SEED),
    }
    models, metrics = {}, {}
    for name, estimator in methods.items():
        model = pipeline(estimator)
        model.fit(x_train,y_train)
        pred = model.predict(x_test)
        score = model.predict_proba(x_test)[:,1] if hasattr(model,"predict_proba") else model.decision_function(x_test)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test,pred)),
            "precision": float(precision_score(y_test,pred,zero_division=0)),
            "recall": float(recall_score(y_test,pred,zero_division=0)),
            "f1": float(f1_score(y_test,pred,zero_division=0)),
            "average_precision":float(average_precision_score(y_test,score)),
            "confusion_matrix":confusion_matrix(y_test,pred,labels=[0,1]).tolist(),
        }
        models[name] = model
    return {"model":models["Logistic regression"], "metrics":metrics,"dataset":summary}

def score_message(message):
    if not isinstance(message,str) or not message.strip():
        raise ValueError("Enter a message to analyze.")
    if len(message)>MAX_LENGTH:
        raise ValueError(f"Maximum message length is {MAX_LENGTH:,} characters.")
    model = train_models()["model"]
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    vec = vectorizer.transform([clean(message)])
    probability = float(model.predict_proba([clean(message)])[0][1])
    names = vectorizer.get_feature_names_out()
    contributions = [(str(names[i]),float(v*classifier.coef_[0,i])) for i,v in zip(vec.indices,vec.data)]
    contributions.sort(key=lambda p:abs(p[1]),reverse=True)
    return {"score":probability,"terms":contributions[:8],"coverage":int(vec.nnz),"model_label":"spam" if probability>=.5 else "ham"}
