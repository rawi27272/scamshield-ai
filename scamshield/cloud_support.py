"""Optional public speech model preparation with bounded, verified downloads."""
import hashlib
import threading
from urllib.request import Request, urlopen
from .avmedia import model_dir

FILES = {
    "config.json": (2249, "a73a28cdfe1c43ccc7202fa333d1f89c202477271407ae9a7f19afa52039cac8"),
    "model.bin": (75538270, "dcb76c6586fc06cbdac6dd21f14cfd129cc4cdd9dce19bf4ffa62e59cbe6e6d1"),
    "tokenizer.json": (2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
    "vocabulary.txt": (459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
}
_lock = threading.Lock()

def _verified(path, size, sha):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha

def prepare_speech():
    """Fetch only known public Hugging Face model files, never a visitor's input."""
    with _lock:
        root = model_dir()
        root.mkdir(parents=True, exist_ok=True)
        for name, (size, sha) in FILES.items():
            target = root / name
            if _verified(target, size, sha):
                continue
            temp = target.with_suffix(target.suffix + ".part")
            try:
                req = Request("https://huggingface.co/Systran/faster-whisper-tiny/resolve/main/" + name,
                              headers={"User-Agent": "ScamShield-AI-Research/1.5"})
                digest = hashlib.sha256()
                count = 0
                with urlopen(req, timeout=45) as response, temp.open("wb") as out:
                    while chunk := response.read(1024 * 1024):
                        count += len(chunk)
                        if count > size:
                            raise ValueError("Unexpected model size")
                        digest.update(chunk)
                        out.write(chunk)
                if count != size or digest.hexdigest() != sha:
                    raise ValueError("Model integrity check failed")
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
        return True
