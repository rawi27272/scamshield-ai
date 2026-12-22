"""Development-only retrieval check using authored fictional questions; not a user benchmark."""
from pathlib import Path
import argparse
import json
import time
from collections import defaultdict
from scamshield import rag

ROOT=Path(__file__).resolve().parent
def evaluate(*,semantic=False):
    queries=json.loads((ROOT/"data"/"rag_eval_queries.json").read_text(encoding="utf-8"))
    rows=[]
    for q in queries:
        start=time.monotonic()
        r=rag.retrieve(q["question"],language=q["language"],semantic=semantic)
        ids=[h["id"] for h in r["hits"]]
        expected=set(q["expected"])
        positions=[i+1 for i,x in enumerate(ids) if x in expected]
        rows.append({"language":q["language"],"in_scope":bool(expected),"top1":bool(ids and ids[0] in expected),
                     "hit_at_3":bool(positions),"recall_at_3":len(expected.intersection(ids))/len(expected) if expected else None,
                     "reciprocal_rank":1/min(positions) if positions else 0.,"abstained":not ids,
                     "retrieval_ms":round((time.monotonic()-start)*1000,1),"expected_ids":list(q["expected"]),"retrieved_ids":ids})
    def summary(seq):
        ins=[x for x in seq if x["in_scope"]];outs=[x for x in seq if not x["in_scope"]]
        return {"questions":len(seq),"in_scope":len(ins),"out_of_scope":len(outs),
                "top1_accuracy":sum(x["top1"] for x in ins)/len(ins) if ins else None,
                "hit_rate_at_3":sum(x["hit_at_3"] for x in ins)/len(ins) if ins else None,
                "mean_recall_at_3":sum(x["recall_at_3"] for x in ins)/len(ins) if ins else None,
                "mrr":sum(x["reciprocal_rank"] for x in ins)/len(ins) if ins else None,
                "out_of_scope_abstention":sum(x["abstained"] for x in outs)/len(outs) if outs else None}
    return {"scope":"Authored development scenarios; not independent real-user accuracy; retrieval only, no LLM generation.",
            "method":"hybrid" if semantic else "lexical","kb_sha256":r["kb_sha256"],"overall":summary(rows),
            "by_language":{lang:summary([x for x in rows if x["language"]==lang]) for lang in rag.LANGUAGES},
            "cases":rows}
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--semantic",action="store_true")
    a=p.parse_args()
    result=evaluate(semantic=a.semantic)
    directory=ROOT/"runtime";directory.mkdir(exist_ok=True)
    path=directory/("rag_eval_hybrid.json" if a.semantic else "rag_eval_lexical.json")
    path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},indent=2))
    print("SUCCESS: Retrieval evaluation report saved:",path)
