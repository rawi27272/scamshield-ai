"""Streamlit Community Cloud entry point; laptop entry point remains app.py."""
import os
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["SCAMSHIELD_HOSTED"] = "1"
os.environ["SCAMSHIELD_COLLECT"] = "false"
os.environ["SCAMSHIELD_ENABLE_LOCAL_LLM"] = "0"
os.environ["SCAMSHIELD_RESEARCH_DIR"] = str(ROOT / "cloud_assets")
os.environ["SCAMSHIELD_WHISPER_DIR"] = str(ROOT / "runtime" / "cloud-whisper-tiny")
# Keep CPU thread counts modest on a shared host.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
