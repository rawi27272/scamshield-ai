"""Opt-in research data storage. Never stores message text, URL or contact data."""
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(os.environ.get("SCAMSHIELD_DB_PATH", str(Path(__file__).resolve().parents[1]/"runtime"/"research.sqlite")))
LABELS = {"spam","legitimate","unsure"}
DATABASE_URL = os.environ.get("DATABASE_URL","").strip()

@contextmanager
def connect():
    if DATABASE_URL:
        import psycopg
        conn=psycopg.connect(DATABASE_URL,connect_timeout=10)
    else:
        DB_PATH.parent.mkdir(parents=True,exist_ok=True)
        conn=sqlite3.connect(DB_PATH,timeout=10)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db(conn):
    pk = "BIGSERIAL PRIMARY KEY" if DATABASE_URL else "INTEGER PRIMARY KEY AUTOINCREMENT"
    conn.execute(f"""CREATE TABLE IF NOT EXISTS feedback (
        id {pk}, created_utc TEXT NOT NULL, content_type TEXT NOT NULL,
        score REAL, risk_label TEXT NOT NULL, signal_count INTEGER NOT NULL,
        language TEXT NOT NULL, user_label TEXT NOT NULL, length_bucket TEXT NOT NULL,
        model_version TEXT NOT NULL
    )""")

def _placeholder(count):
    return ",".join(["%s" if DATABASE_URL else "?"]*count)

def insert_feedback(*, consent, content_type, score, risk_label, signal_count, language, user_label, length):
    if consent is not True:
        raise ValueError("Explicit consent is required.")
    if content_type not in {"message","url","image","pdf","audio","video"} or user_label not in LABELS:
        raise ValueError("Invalid feedback.")
    if score is not None and not 0<=score<=1:
        raise ValueError("Invalid score.")
    bucket = "1–80" if length<=80 else "81–160" if length<=160 else "161+"
    from . import __version__
    with connect() as conn:
        init_db(conn)
        conn.execute(f"INSERT INTO feedback (created_utc,content_type,score,risk_label,signal_count,language,user_label,length_bucket,model_version) VALUES ({_placeholder(9)})",
          (datetime.now(timezone.utc).date().isoformat(),content_type,round(score,2) if score is not None else None,risk_label,int(signal_count),language,user_label,bucket,__version__))

def stats():
    with connect() as conn:
        init_db(conn)
        total=conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        grouped=dict(conn.execute("SELECT user_label, COUNT(*) FROM feedback GROUP BY user_label").fetchall())
        return {"total":total,"labels":grouped,"persistent":bool(DATABASE_URL)}
