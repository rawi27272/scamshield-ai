# ScamShield AI

**Explainable digital scam screening — M.Tech AI & Data Science project**

Developer: Raviranjan Kumar | B.Tech CSE, NIT Calicut | M.Tech AI & Data Science, NIELIT Ajmer.

ScamShield AI is a Python/Streamlit application that combines an actual English SMS spam classifier, transparent scam-pattern heuristics, a non-networking URL checker, a reproducible model comparison dashboard and optional structured research feedback.

## Features
- Overview dashboard, session-only recent scans, real benchmark statistics.
- Message scanner: TF-IDF + class-balanced logistic regression, explanatory term contributions, keyword warnings, conservative multilingual limitations, JSON report.
- URL checker: visible URL lexical features only; never fetches URLs.
- Research lab: Logistic Regression, Multinomial Naive Bayes and Linear SVM; confusion matrices and precision/recall/F1/accuracy/AP on the same held-out benchmark.
- SQLite feedback store, with optional PostgreSQL for durable hosted collection. Feedback requires explicit opt-in and contains no raw message or URL.
- Privacy notice, safety guide, and developer profile with configurable social media links.
- Public benchmark dataset with source attribution; deterministic split and automated tests.

## Quick start (Windows / macOS / Linux)
Install Python 3.12 and Git. Extract the project folder. Open a terminal in that folder.

```sh
python -m venv .venv
```

Activate the environment:
- Windows PowerShell: ` .\.venv\Scripts\Activate.ps1 `
- Windows Command Prompt: ` .venv\Scripts\activate.bat `
- macOS/Linux: ` source .venv/bin/activate `

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally http://localhost:8501. Training happens automatically on first load and is cached. No OpenAI, Gemini, Hugging Face or other paid API key is needed.

## GitHub (new repository)
First choose a suitable public or private repository and configure GitHub credentials **locally or through approved authorization**. Never share a password, personal access token or DB password in chat. An existing GitHub repository must be inspected before pushing; do not overwrite an existing project.

For a new empty repository named `scamshield-ai`:

```sh
git init -b main
git add .
git commit -m "Initial ScamShield AI research prototype"
git remote add origin https://github.com/YOUR_USERNAME/scamshield-ai.git
git push -u origin main
```

Set the Git author name/email if Git requests them. The repository ignores runtime database files, secrets and virtual environments. Review `profile.toml` before publication; only include links you authorize for public use.

## Free deployment (Streamlit Community Cloud)
1. Sign in at https://share.streamlit.io/ with your authorized GitHub account.
2. Connect the account or repository when asked. Create a new app from an existing GitHub repository.
3. Select `YOUR_USERNAME/scamshield-ai`, branch `main`, and main file `app.py`. Select Python 3.12 if prompted.
4. Choose an available application subdomain, then deploy.
5. Verify that Overview loads, scan a synthetic message, check a URL, inspect research metrics and confirm Data & privacy.
6. If collecting lasting data, set up a persistent PostgreSQL database first; otherwise leave collection disabled for public research use or acknowledge potential loss of local database files. See below.

Free hosting is subject to provider terms, resource limits, availability and future plan changes. A free subdomain is not a custom domain. This repository is deployment-ready but a public URL is not created until a signed-in user deploys it.

## Data collection and persistence
Local SQLite creates `runtime/research.sqlite` when the first feedback/store request occurs. Only voluntary structured labels and derived metadata are collected, not user message contents or URLs. Do not deploy real research collection without appropriate consent, ethics review and a retention policy.

To disable collection, set environment variable `SCAMSHIELD_COLLECT=false` or set `SCAMSHIELD_COLLECT = false` in Streamlit Secrets.
For durable hosted storage, set `DATABASE_URL` to an authorized PostgreSQL connection URL in Streamlit **Secrets**, never in Git:

```toml
DATABASE_URL = "postgresql://USERNAME:PASSWORD@HOST:5432/DBNAME?sslmode=require"
```

The app also reads `DATABASE_URL` from the environment. The schema is initialized automatically. A separately chosen free PostgreSQL provider may have storage limits, suspension, or plan changes; persistent remote storage has not been provisioned or verified in this project. Do not promise persistent research data until the database is configured and tested.

## Developer profile
Edit `profile.toml` to add your exact HTTPS LinkedIn, Instagram, Facebook and GitHub profile URLs. Blank links are omitted; no fake links are generated.

## Dataset and methodology
Source: Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84. UCI dataset page: https://archive.ics.uci.edu/dataset/228/sms+spam+collection. Dataset license is CC BY 4.0; the original accompanying readme is included. The corpus is an older English SMS spam benchmark rather than a gold-standard contemporary scam dataset. The dataset archive is directly sourced from UCI.

The training code normalizes text and replaces contact patterns/numbers with tokens, removes normalized duplicates and conflicting labels before splitting, uses a stratified 80/20 holdout with seed 42, fits TF-IDF **only on the training partition**, and compares three supervised baselines. Features are word unigrams and bigrams; data cleaning is fixed and deterministic. Logistic regression is the deployed model for interpretability and continuous scoring. No held-out tuning is performed. The model score is uncalibrated and does not confirm fraud.

Benchmark results from this run (5,574 original rows, 5,135 distinct normalized rows, 4,108 train, 1,027 test):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Logistic regression | 98.34% | 93.50% | 92.74% | 93.12% |
| Multinomial Naive Bayes | 97.96% | 99.05% | 83.87% | 90.83% |
| Linear SVM | 98.93% | 99.13% | 91.94% | 95.40% |

Numbers are on the specific held-out English benchmark, not real-world fraud detection accuracy. SVM performed best in F1 for this split; Logistic Regression is used in the UI for continuous score and direct linear explanations. Automatic test-set evaluation is not proof of generalization or novelty.

## Project phases and research
1. Baselines, data ingestion, deduplication, training and evaluation.
2. Dashboard, scan flows, privacy-sensitive feedback store, QA and deployment.
3. Future: collect a consented, redacted and ethically approved contemporary Indian multilingual annotated dataset. Current structured feedback is **not** adequate to train a new text classifier on its own.
4. Future: compare character and multilingual models, uncertainty calibration, text + lexical feature fusion, ablation, cross-domain tests, independent annotation agreement, and external evaluation.
5. Future: paper based on literature review and genuinely demonstrated novelty, not just a polished application.

Suggested working title: *Toward Explainable Multilingual Digital Scam Screening: A Reproducible Hybrid Text and URL Feature Framework.* This is a research direction, not a completed research publication or established novelty claim.

## Limitations
The classifier is trained on English SMS spam, not every kind of fraud, not emails, and not Hindi/Hinglish. Non-English and code-mixed heuristics are experimental. The link checker does not predict maliciousness through a trained model and does not resolve URLs or access live threat databases. The system may miss dangerous content or flag legitimate messages. Always verify independently.

The dashboard is an initial research MVP. There is no account authentication, individual user tracking, admin panel, messaging-service integration, automated retraining, screenshot OCR, or live phishing feed. User-feedback labels are unverified. A durable hosted database requires configuration and separate validation.

## Verification
Run `python -m unittest discover -s tests -v` from the project folder. Automated CI is in `.github/workflows/tests.yml`. Real application and database test results depend on the runtime environment; see TEST_RESULTS.md for this build's checks.
