"""Check local retrieval and, on explicit request, actual local Qwen generation."""
import argparse
import json
import os
from scamshield import rag

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live",action="store_true",help="Explicitly call the already configured loopback-only Ollama service with a fictional question.")
    p.add_argument("--semantic",action="store_true",help="Use locally prepared MiniLM encoder.")
    args=p.parse_args()
    result=rag.retrieve("A buyer asks me to scan a QR code and enter a PIN to receive cashback.",semantic=args.semantic)
    if "upi_qr" not in [h["id"] for h in result["hits"]]:raise SystemExit("Expected verified QR guidance was not retrieved.")
    print("SUCCESS: RAG retrieval ready.",result["method"],flush=True)
    print("Retrieved source IDs:",[h["id"] for h in result["hits"]],flush=True)
    if args.live:
        os.environ["SCAMSHIELD_ENABLE_LOCAL_LLM"]="1"
        try:answer=rag.generate_local(result)
        except Exception as exc:raise SystemExit(f"Local generation not verified ({type(exc).__name__}). Check that local-only Ollama is running, the exact model is installed, and try again. Retrieval-only mode remains functional.") from None
        print(json.dumps(answer,ensure_ascii=False,indent=2))
        print("SUCCESS: actual local Qwen generation and structural citation check completed. Human factual review still required.")
if __name__=="__main__":main()
