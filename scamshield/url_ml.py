"""Offline URL lexical feature extraction, training and model inference."""
import hashlib
import ipaddress
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np
from . import __version__

ROOT=Path(__file__).resolve().parents[1]
FEATURES=[
    "url_length","host_length","path_length","query_length","fragment_length",
    "host_dots","host_hyphens","host_digits","url_digits","url_special_chars",
    "path_segments","query_parameters","percent_encoded","at_sign","https",
    "has_ip_host","has_punycode","subdomain_count","domain_length","suffix_length",
    "host_entropy","url_entropy","keyword_count","shortener","embedded_credentials",
    "host_nonascii","file_extension","host_digit_ratio","url_digit_ratio"
]
KEYWORDS=("login","verify","secure","account","update","password","wallet","reward","bank","kyc","otp","payment")
DATA_URL="https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
DATA_CITATION="Prasad & Chandra (2024), PhiUSIIL Phishing URL (Website), UCI ML Repository, DOI 10.1016/j.cose.2023.103545, CC BY 4.0"
MAX_URL=4096

def directories():
    research=Path(os.environ.get("SCAMSHIELD_RESEARCH_DIR","")) if os.environ.get("SCAMSHIELD_RESEARCH_DIR") else None
    if research is None and os.name=="nt" and Path("D:/ScamShield_Research").is_dir():
        research=Path("D:/ScamShield_Research")
    if research:
        return research/"datasets"/"phiusiil",research/"models"/"phishing-url"
    return ROOT/"runtime"/"url-research",ROOT/"runtime"/"phishing-url"

@lru_cache(maxsize=1)
def extractor():
    import tldextract
    # Use the bundled public suffix snapshot, not network calls.
    return tldextract.TLDExtract(suffix_list_urls=(),cache_dir=None,include_psl_private_domains=True)

def entropy(s):
    if not s:return 0.0
    n=len(s)
    return -sum((c/n)*math.log2(c/n) for c in Counter(s).values())

def parse(url):
    url=str(url).strip()
    if not url or len(url)>MAX_URL:raise ValueError("URL is empty or exceeds the study length limit.")
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://",url):url="https://"+url
    p=urlsplit(url)
    host=(p.hostname or "").lower().rstrip(".")
    if p.scheme not in {"http","https"} or not host or re.search(r"\s",host):
        raise ValueError("Use a valid HTTP or HTTPS URL.")
    try:ipaddress.ip_address(host);ip=1
    except ValueError:ip=0
    entry=extractor()(host)
    group=host if ip or not entry.domain or not entry.suffix else entry.domain+"."+entry.suffix
    return url,p,host,entry,group,ip

def feature_row(value):
    url,p,h,entry,group,ip=parse(value)
    path=p.path; low=url.lower()
    hd=sum(c.isdigit() for c in h); ud=sum(c.isdigit() for c in url)
    f=[
        len(url),len(h),len(path),len(p.query),len(p.fragment),
        h.count("."),h.count("-"),hd,ud,sum(not c.isalnum() for c in url),
        sum(bool(x) for x in path.split("/")),len(p.query.split("&")) if p.query else 0,
        len(re.findall(r"%[0-9a-fA-F]{2}",url)),url.count("@"),int(p.scheme=="https"),
        ip,int("xn--" in h),len(entry.subdomain.split(".")) if entry.subdomain else 0,
        len(entry.domain),len(entry.suffix),entropy(h),entropy(url),
        sum(k in low for k in KEYWORDS),int(h in {"bit.ly","tinyurl.com","t.co","is.gd","cutt.ly","shorturl.at"}),
        int(p.username is not None or p.password is not None),
        int(any(ord(c)>127 for c in h)),int(bool(re.search(r"\.[a-zA-Z0-9]{1,7}$",path))),
        hd/max(len(h),1),ud/max(len(url),1)
    ]
    return np.asarray(f,dtype=np.float32),group,url

def manifest_path():return directories()[1]/"manifest.json"

def study_metrics():
    try:return json.loads(manifest_path().read_text(encoding="utf-8"))
    except (OSError,ValueError):return None

@lru_cache(maxsize=1)
def _load_model(path,expected_sha):
    import joblib
    model_file=Path(path)
    with model_file.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    if digest!=expected_sha:raise ValueError("Trusted local model artifact checksum mismatch. Retrain locally.")
    return joblib.load(model_file)

def predict_url(url):
    meta=study_metrics()
    if not meta:return None
    if meta.get("feature_names")!=FEATURES:raise ValueError("Model feature schema changed; retrain locally.")
    feature,_,_=feature_row(url)
    directory=directories()[1]
    model=_load_model(str(directory/"model.joblib"),meta["model_sha256"])
    score=float(model.predict_proba(feature.reshape(1,-1))[0,1])
    threshold=float(meta["threshold"])
    return {"score":score,"threshold":threshold,"flagged":score>=threshold,"model":meta["selected_model"]}
