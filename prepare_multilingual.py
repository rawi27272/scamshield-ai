"""Download verified public safetensors model artifacts. No uploads or login."""
import hashlib
from urllib.request import Request, urlopen
from scamshield.multilingual import encoder_dir, MODEL_REPO, REVISION, ENCODER_FILES, sha256

def prepare():
    dest=encoder_dir()
    dest.mkdir(parents=True,exist_ok=True)
    print("Encoder location:",dest,flush=True)
    for name, (source,expected,limit) in ENCODER_FILES.items():
        path=dest/name
        if path.is_file() and sha256(path)==expected:
            print("Already verified:",name,flush=True)
            continue
        part=path.with_suffix(path.suffix+".part")
        print("Downloading",source,flush=True)
        try:
            req=Request(f"https://huggingface.co/{MODEL_REPO}/resolve/{REVISION}/{source}",headers={"User-Agent":"ScamShield-AI/1.4"})
            digest=hashlib.sha256()
            count=0
            with urlopen(req,timeout=90) as res,part.open("wb") as out:
                while chunk:=res.read(1024*1024):
                    count+=len(chunk)
                    if count>limit:raise RuntimeError("File exceeds expected size")
                    digest.update(chunk);out.write(chunk)
                    if count%(10*1024*1024)==0:print(f"{count//(1024*1024)} MiB downloaded",flush=True)
            if digest.hexdigest()!=expected:raise RuntimeError("Checksum failed. File rejected.")
            part.replace(path)
        except Exception as exc:
            part.unlink(missing_ok=True)
            raise SystemExit(f"Download failed: {exc}. Please retry or share the error.") from None
    print("SUCCESS: Multilingual Transformer encoder ready.",flush=True)

if __name__=="__main__":
    prepare()
