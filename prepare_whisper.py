"""Download the freely available multilingual tiny speech model once, from its official repository."""
from pathlib import Path
import hashlib
from urllib.request import urlopen,Request
from scamshield.avmedia import MODEL_REPO, MODEL_FILES, model_dir, model_ready

MODEL_SHA256="dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"
def download():
    dest=model_dir();dest.mkdir(parents=True,exist_ok=True)
    for name in MODEL_FILES:
        path=dest/name
        if path.is_file() and path.stat().st_size>0:
            if name!="model.bin":
                continue
            with path.open("rb") as f:
                if hashlib.file_digest(f,"sha256").hexdigest()==MODEL_SHA256:continue
        part=dest/(name+".part")
        print("Downloading",name,flush=True)
        try:
            request=Request(f"https://huggingface.co/{MODEL_REPO}/resolve/main/{name}",headers={"User-Agent":"ScamShield-AI-Research/1.2"})
            digest=hashlib.sha256();count=0
            with urlopen(request,timeout=60) as res,part.open("wb") as out:
                while True:
                    chunk=res.read(1024*1024)
                    if not chunk:break
                    digest.update(chunk);out.write(chunk);count+=len(chunk)
                    if name=="model.bin" and count%(10*1024*1024)==0:print(f"{count/1024/1024:.0f} MiB downloaded",flush=True)
            if not count:raise RuntimeError("Empty download")
            if name=="model.bin" and digest.hexdigest()!=MODEL_SHA256:
                raise RuntimeError("Model checksum mismatch; download was rejected.")
            part.replace(path)
        except Exception as e:
            part.unlink(missing_ok=True)
            raise SystemExit(f"Download failed for {name}: {e}. Check your connection and retry.") from None
    if not model_ready():raise SystemExit("Download incomplete. Retry.")
    print("SUCCESS: Speech model is ready:",dest)

if __name__=="__main__":
    print("Model location:",model_dir())
    download()
