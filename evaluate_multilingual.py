"""Optional independent, authorized cross-language evaluation. No raw messages in report."""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np
from scamshield.model import clean, load_data, MAX_LENGTH
from scamshield.multilingual import study, encoder_ready, embed, predict_embedding, classifier_dir
from train_multilingual import measure

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",help="UTF-8 CSV with text,label,language columns; labels ham/spam")
    p.add_argument("--source",required=True,help="Dataset reference and provenance; no personal details")
    args=p.parse_args()
    m=study()
    if m is None or not encoder_ready():raise SystemExit("Prepare and train the multilingual model first.")
    original=set(load_data()[0]);seen=set();groups=defaultdict(list);removed=0
    with open(args.csv,encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not {"text","label","language"}.issubset(reader.fieldnames or []):raise SystemExit("Required columns: text,label,language")
        for row in reader:
            text=(row.get("text") or "").strip();label=(row.get("label") or "").lower().strip();lang=(row.get("language") or "").strip().lower()
            if label not in {"ham","spam"} or not lang or not text or len(text)>MAX_LENGTH:
                raise SystemExit("All rows require valid ham/spam label, language and message of <=10,000 characters.")
            t=clean(text)
            if t in original or t in seen:removed+=1;continue
            seen.add(t);groups[lang].append((t,int(label=="spam")))
    result={"source":args.source,"removed_exact_normalized_overlap_or_duplicates":removed,"scope":"Independent supplied data; normalized overlap removal does not establish absence of semantic or template overlap.","languages":{},"generated_utc":datetime.now(timezone.utc).isoformat()}
    for lang,rows in groups.items():
        x,y=zip(*rows)
        if len(set(y))!=2:
            result["languages"][lang]={"rows":len(rows),"metrics":None,"note":"Both classes required."};continue
        vec=embed(x,progress=True)
        scores=[predict_embedding(v,m) for v in vec]
        result["languages"][lang]={"rows":len(rows),"ham":y.count(0),"spam":y.count(1),"metrics":measure(y,scores)}
    dest=classifier_dir()/"independent-evaluation.json"
    dest.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
    print("Saved metrics only:",dest)
if __name__=="__main__":main()
