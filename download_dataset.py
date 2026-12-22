"""Optional reproducible download: original dataset from the UCI repository."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO
import hashlib

root=Path(__file__).resolve().parent/"data"
root.mkdir(exist_ok=True)
url="https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
with urlopen(url,timeout=60) as source:
    data=source.read()
with ZipFile(BytesIO(data)) as archive:
    corpus=archive.read("SMSSpamCollection")
    (root/"SMSSpamCollection").write_bytes(corpus)
    (root/"uci_readme.txt").write_bytes(archive.read("readme"))
print("Downloaded UCI SMS Spam Collection. SHA256:",hashlib.sha256(corpus).hexdigest())
