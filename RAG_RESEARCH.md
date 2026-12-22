# ScamShield AI v1.5 — source-grounded GenAI assistant

## Architecture
1. A fictional or non-sensitive user question is entered in English, Hindi or Hinglish.
2. Best-effort redaction removes URLs, email addresses, explicitly marked secrets, and long numeric strings. This is not guaranteed anonymization; never paste private details.
3. Thirteen curated records from RBI, NPCI, CERT-In and I4C are indexed in an independent SQLite database (runtime/rag_knowledge.sqlite3). It stores only the bundled public guidance and source metadata, never user queries or chat history.
4. Sparse vector search uses character TF-IDF and cosine similarity, with multilingual query terms; optional hybrid search adds the existing frozen MiniLM encoder. The app abstains if domain/similarity checks find insufficient evidence. These checks are imperfect.
5. Optional local LLM synthesizes an answer from retrieved passages, using Qwen2.5 1.5B Instruct (Apache 2.0, Q4_K_M, approximately 986 MB). No paid API, no cloud model. The client accepts only the fixed loopback service 127.0.0.1:11434, fixed local model tag, no environment proxies or HTTP redirects and no tools.
6. Strict JSON model output is validated: each generated claim must cite a retrieved source ID. Structural citation validation is not a factual-accuracy or entailment check. Generated claims are shown separately from curated evidence and cannot establish scam/safety verdicts. Invalid outputs fall back to retrieved source passages. For potential financial fraud loss, urgent verified reporting guidance is prioritized rather than invoking generation.
7. Export a guidance JSON with cited evidence and any generated claims; the raw query is excluded. Review exports for accidental personal information because generated text can echo input.

Official source links and reviewed date are stored with each curated paraphrase in data/rag_knowledge.json. These are dated snapshots (reviewed 2026-12-22), not live advisories. Open the primary sources for current information.

## Start with retrieval only (no additional third-party runtime)
After applying the update:
  python verify_rag.py
  python evaluate_rag.py
  python -m streamlit run app.py

Choose AI safety assistant. The base retrieval mode works on a free hosted instance too. The optional local LLM requires a runtime on the SAME machine as the app server. A hosted free Streamlit instance cannot access your laptop's loopback service; never expose it to the internet to make this work.

## Enable local GenAI on your Windows laptop
1. Install the official Windows Ollama application: https://ollama.com/download/windows . If Windows blocks an installer, do not disable security features; keep using retrieval-only and report the error.
2. Quit Ollama from its Windows tray icon if it is already running. Open a separate VS Code terminal for the local server. Run:
    $env:OLLAMA_NO_CLOUD = "1"
    $env:OLLAMA_HOST = "127.0.0.1:11434"
    $env:OLLAMA_MODELS = "D:\ScamShield_Research\models\ollama"
    ollama serve
   Keep this terminal open. Configure no-cloud before starting the server. See logs for cloud disabled status, as documented by Ollama. Do not expose the server on LAN, configure cloud models, or sign in for cloud access. The vendor's installer/update mechanism may use the internet independently; the ScamShield generation client calls loopback only.
3. In another VS Code terminal:
    ollama pull qwen2.5:1.5b-instruct
    ollama list
   This intentionally downloads the public ~986 MB model using the local runtime. The local CPU/GPU selection is managed by Ollama. 8 GB RAM should be treated as a constrained setup; close unnecessary applications, keep the context at 2048 and unload the model after each answer. If out-of-memory errors occur, use retrieval-only instead.
4. From your existing project directory:
    .\.venv\Scripts\python.exe verify_rag.py --live
   This uses a fictional QR/refund question. Actual model output must pass the citation-ID/format validation; verify the claims against the retrieved sources.
5. Enable generation in the app's terminal:
    $env:SCAMSHIELD_ENABLE_LOCAL_LLM = "1"
    .\.venv\Scripts\python.exe -m streamlit run app.py
   For normal public/cloud hosting leave SCAMSHIELD_ENABLE_LOCAL_LLM unset.
6. Optionally run hybrid retrieval:
    .\.venv\Scripts\python.exe verify_rag.py --semantic
    .\.venv\Scripts\python.exe evaluate_rag.py --semantic

The initial development environment validated retrieval, dashboard and mock local API contract; actual Ollama generation is to be verified by the user on Windows. No paid API or cloud sign-in is needed.

Docs: https://docs.ollama.com/faq ; https://docs.ollama.com/api/chat ; https://docs.ollama.com/capabilities/structured-outputs ; https://ollama.com/library/qwen2.5:1.5b-instruct

## Research evaluation
Run python evaluate_rag.py. Uses 33 explicitly authored demonstration questions, 27 in-scope and 6 unrelated. Nine in-scope and two unrelated per language. The queries are used for development and scope guard tuning, not independent data. Report top-1 hit, hit rate@3, mean recall@3, MRR and irrelevant-query abstention. These are retrieval metrics, NOT classification accuracy or generated-answer accuracy. No measured GenAI fact accuracy is claimed.
For a defensible study, gather a new separately authored/labeled and representative question set; hold it out from rule/threshold tuning. Human reviewers should check answer usefulness, correctness, citation entailment, unsupported claims, safety, latency, and abstentions. Compare retrieval-only vs local RAG generation, and sparse vs hybrid retrieval. Report model sizes, generation settings and CPU limitations. See data/rag_eval_queries.json for transparent development cases and source metadata in data/rag_knowledge.json.
