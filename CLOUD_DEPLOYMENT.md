# ScamShield AI v1.5 public demo

This is a deployment-only update. The original `app.py` remains the local entry
point. Use `cloud_app.py` on Streamlit Community Cloud. The public app is intended
for fictional/non-sensitive demonstrations, not fraud confirmation or secure
processing of real financial documents.

## Prepare on Windows

From the existing project root, use the already installed virtual environment:

    .\.venv\Scripts\python.exe prepare_cloud.py
    .\.venv\Scripts\python.exe -m pip check
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

For a local simulation of the public app:

    .\.venv\Scripts\python.exe -m streamlit run cloud_app.py

Stop it with Ctrl+C. The local application can still be run using app.py in a
separate process. The update installer backs up the old files in runtime.

## GitHub

Review the staged filenames carefully. Only add the intended source and public
benchmark artifacts. No .venv, runtime, private databases or secrets.

    git add -- app.py cloud_app.py prepare_cloud.py packages.txt CLOUD_DEPLOYMENT.md cloud_assets/ scamshield/cloud_support.py requirements.txt requirements-rag.txt RAG_RESEARCH.md evaluate_rag.py verify_rag.py data/rag_knowledge.json data/rag_eval_queries.json scamshield/__init__.py scamshield/rag.py tests/test_app.py tests/test_rag.py tests/test_cloud.py
    git diff --cached --stat
    git status --short
    git commit -m "ScamShield AI v1.5 - RAG assistant and public cloud demo"
    git push origin main

Verify the GitHub commit before tagging v1.5.0. Keep the repository private if
desired; do not share credentials. If a previously shared password is still in use,
change it and use GitHub browser sign-in.

## Streamlit Community Cloud

Open https://share.streamlit.io/ and sign in using your own GitHub account.
Authorize access to your repository if prompted. Create a new app:

- Repository: rawi27272/scamshield-ai
- Branch: main
- Main file: cloud_app.py
- Python: 3.12 (Advanced settings)
- Custom app URL/subdomain: scamshield-ai-raviranjan (only if available)

Deploy, inspect logs, and test the pages. In app settings, enable public sharing
if needed. This allows sharing the hosted app without making source code public.
The URL is assigned by Streamlit; copy the real URL after deployment succeeds.

## Hosted limitations

- Text model, URL model, OCR/PDF and lexical source-cited RAG run on the host.
- Audio/video requires the optional verified Whisper download; CPU/memory and
  network limits can prevent it from running reliably. The local version remains.
- Full Transformer inference and live Qwen generation remain local only; the
  hosted app displays actual saved research metrics and recorded local GenAI
  output, labeled explicitly, not simulated as live.
- Feedback collection is disabled in hosted mode. The existing local feature
  stays available. Visitors should not upload sensitive content. The hosting
  service may separately process request logs.
- Free hosting is subject to resource limits and can sleep. No high-accuracy
  guarantee or independent production validation is claimed.
