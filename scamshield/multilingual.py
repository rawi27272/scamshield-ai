"""Local, frozen multilingual sentence encoder and transparent linear spam classifier."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
from .model import clean, MAX_LENGTH

ROOT=Path(__file__).resolve().parents[1]
MODEL_REPO="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION="8d6b950845285729817bf8e1af1861502c2fed0c"
ENCODER_FILES={
    "model.safetensors":("model.safetensors","eaa086f0ffee582aeb45b36e34cdd1fe2d6de2bef61f8a559a1bbc9bd955917b",500*1024*1024),
    "config.json":("config.json","6300193cb75e01cf80c96decef7187dfb33094d97cc1490b7ead6ff134476e4e",100000),
    "tokenizer.json":("tokenizer.json","2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",12*1024*1024),
}
DIM=384
MAX_TOKENS=128
BATCH=12
def research_root():
    custom=os.environ.get("SCAMSHIELD_RESEARCH_DIR")
    if custom:return Path(custom)
    if os.name=="nt" and Path("D:/ScamShield_Research").is_dir():return Path("D:/ScamShield_Research")
    return ROOT/"runtime"
def encoder_dir():return research_root()/"models"/"multilingual-minilm"
def classifier_dir():return research_root()/"models"/"multilingual-spam"
def sha256(path):
    with Path(path).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def encoder_ready():
    return all((encoder_dir()/name).is_file() for name in ENCODER_FILES)
def pool(tokens,mask):
    tokens=np.asarray(tokens,dtype=np.float32)
    mask=np.asarray(mask,dtype=np.float32)[...,None]
    mean=(tokens*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
    return mean/np.maximum(np.linalg.norm(mean,axis=1,keepdims=True),1e-12)
def layer_norm(x, weight, bias, eps=1e-12):
    centered=x-x.mean(axis=-1,keepdims=True)
    return centered/np.sqrt(np.square(centered).mean(axis=-1,keepdims=True)+eps)*weight+bias

def linear(x,w,b):
    return (x.reshape(-1,x.shape[-1]) @ w.T + b).reshape(*x.shape[:-1],w.shape[0])

def attention(q,k,v,mask,heads=12):
    b,n,d=q.shape
    depth=d//heads
    def split(t):return t.reshape(b,n,heads,depth).transpose(0,2,1,3)
    q,k,v=map(split,(q,k,v))
    logits=(q @ k.transpose(0,1,3,2))/np.float32(np.sqrt(depth))
    logits=np.where(mask[:,None,None,:]!=0,logits,np.float32(-10000))
    logits-=logits.max(axis=-1,keepdims=True)
    p=np.exp(logits)
    p/=p.sum(axis=-1,keepdims=True)
    return (p@v).transpose(0,2,1,3).reshape(b,n,d)

class Encoder:
    """Exact FP32 BERT inference for this fixed, checksum-verified model.

    NumPy/SciPy + SafeTensors only, no ONNX Runtime, model hub SDK or network.
    The pretrained weights remain frozen; only the linear classifier is trained.
    """
    def __init__(self,directory):
        from tokenizers import Tokenizer
        from safetensors import safe_open
        for name,(_,expected,_) in ENCODER_FILES.items():
            if sha256(directory/name)!=expected:raise ValueError("Encoder integrity check failed. Run prepare_multilingual.py.")
        cfg=json.loads((directory/"config.json").read_text())
        expected={"model_type":"bert","hidden_size":DIM,"num_hidden_layers":12,"num_attention_heads":12,"hidden_act":"gelu","intermediate_size":1536,"position_embedding_type":"absolute","layer_norm_eps":1e-12}
        if any(cfg.get(k)!=v for k,v in expected.items()):
            raise ValueError("Unexpected encoder architecture.")
        self.tokenizer=Tokenizer.from_file(str(directory/"tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        pad=self.tokenizer.token_to_id("<pad>")
        if pad is None:raise ValueError("Tokenizer has no padding token.")
        pad_token=self.tokenizer.id_to_token(pad)
        if pad_token is None:raise ValueError("Tokenizer has no padding token.")
        self.tokenizer.enable_padding(pad_id=pad,pad_token=pad_token)
        with safe_open(str(directory/"model.safetensors"),framework="numpy") as handle:
            keys=set(handle.keys())
            prefix="bert." if "bert.embeddings.word_embeddings.weight" in keys else ""
            self.weights={}
            for name in keys:
                key=name.removeprefix(prefix)
                if key.startswith(("embeddings.","encoder.layer.")) and not key.endswith(("position_ids","token_type_ids")):
                    w=handle.get_tensor(name)
                    if w.dtype!=np.float32:raise ValueError("Unexpected pretrained weight dtype.")
                    self.weights[key]=w
        if self.weights["embeddings.word_embeddings.weight"].shape!=(cfg["vocab_size"],DIM):raise ValueError("Incompatible embeddings.")
        self.eps=cfg["layer_norm_eps"]

    def encode(self,texts):
        from scipy.special import erf
        from threadpoolctl import threadpool_limits
        if not texts:return np.empty((0,DIM),dtype=np.float32)
        e=self.tokenizer.encode_batch(list(texts))
        ids=np.asarray([v.ids for v in e],dtype=np.int64)
        mask=np.asarray([v.attention_mask for v in e],dtype=np.int64)
        types=np.asarray([v.type_ids for v in e],dtype=np.int64)
        w=self.weights
        def dense(x,name):return linear(x,w[name+".weight"],w[name+".bias"])
        def norm(x,name):return layer_norm(x,w[name+".weight"],w[name+".bias"],self.eps)
        with threadpool_limits(limits=min(4,os.cpu_count() or 1),user_api="blas"):
            x=w["embeddings.word_embeddings.weight"][ids]+w["embeddings.position_embeddings.weight"][np.arange(ids.shape[1])][None,:,:]+w["embeddings.token_type_embeddings.weight"][types]
            x=norm(x,"embeddings.LayerNorm")
            for i in range(12):
                k=f"encoder.layer.{i}."
                q=dense(x,k+"attention.self.query")
                key=dense(x,k+"attention.self.key")
                val=dense(x,k+"attention.self.value")
                ctx=attention(q,key,val,mask)
                x=norm(x+dense(ctx,k+"attention.output.dense"),k+"attention.output.LayerNorm")
                z=dense(x,k+"intermediate.dense")
                z=np.float32(.5)*z*(np.float32(1)+erf(z/np.float32(np.sqrt(2))))
                x=norm(x+dense(z,k+"output.dense"),k+"output.LayerNorm")
            return pool(x,mask)

@lru_cache(maxsize=1)
def _encoder(directory):return Encoder(Path(directory))

def embed(texts,progress=False):
    if not len(texts):return np.empty((0,DIM),np.float32)
    enc=_encoder(str(encoder_dir()))
    # Group similarly sized messages, then restore the input order.
    order=sorted(range(len(texts)),key=lambda i:len(texts[i]))
    output=np.empty((len(texts),DIM),np.float32)
    for start in range(0,len(texts),BATCH):
        idx=order[start:start+BATCH]
        output[idx]=enc.encode([texts[i] for i in idx])
        done=min(len(texts),start+BATCH)
        if progress and (done%240==0 or done==len(texts)):
            print(f"Embeddings: {done:,}/{len(texts):,}",flush=True)
    return output

def study():
    try:
        p=classifier_dir()/"study.json"
        m=json.loads(p.read_text(encoding="utf-8"))
        if m["encoder_sha256"]!=ENCODER_FILES["model.safetensors"][1]:return None
        return m
    except (OSError,ValueError,KeyError,TypeError):return None

def predict_embedding(vector,meta):
    weights=np.asarray(meta["weights"],dtype=np.float64)
    if weights.shape!=(DIM,) or not np.isfinite(weights).all():raise ValueError("Invalid classifier weights. Retrain.")
    z=float(np.dot(np.asarray(vector),weights)+float(meta["intercept"]))
    if not np.isfinite(z):raise ValueError("Invalid model response.")
    return float(1/(1+np.exp(-np.clip(z,-60,60))))

def predict_message(text):
    if not isinstance(text,str) or not text.strip() or len(text)>MAX_LENGTH:raise ValueError(f"Enter text of 1–{MAX_LENGTH:,} characters.")
    meta=study()
    if not encoder_ready() or meta is None:return None
    return predict_embedding(embed([clean(text)])[0],meta)
