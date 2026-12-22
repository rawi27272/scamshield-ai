# Build and verification record

Environment: isolated Linux project workspace, Python 3.12.16, scikit-learn 1.8.0, pandas 2.2.3, Streamlit 1.69.0, Plotly 7.2.0.

- UCI dataset downloaded successfully; 5,574 labeled source rows.
- Normalized unique rows: 5,135 (4,517 ham, 618 spam). Fixed stratified split: 4,108 train, 1,027 holdout.
- All 3 actual models trained and evaluated successfully. Results are in model_evaluation.json.
- `python -m unittest discover -s tests -v`: **11/11 PASS**, including a Streamlit AppTest integration flow through all seven pages, synthetic message analysis, non-networking URL inspection, consent refusal and opt-in submission, database aggregate update, and session dashboard scan count.
- Python compilation checked.
- Streamlit server started at the local workspace address 127.0.0.1:8501.
- SQLite feedback integration tested with temporary storage.
- PostgreSQL adapter supplied, but no actual remote database provisioned or tested.
- This testing was in the ChatGPT execution workspace, not the developer's Windows/Android/personal machine.
- GitHub account authorization and hosting account access have not been established; no public repository or public URL is claimed.
- Public social profile URLs were not provided and remain blank.
- Visual browser screenshot testing could not complete: Chromium executable unavailable and Playwright's browser download was blocked. AppTest verified page execution and interactive logic, not pixel-level layout.

## Windows setup package verification
- Reinstalled/confirmed all pinned Python requirements, including psycopg 3.3.10 and psycopg-binary 3.3.10.
- `python -m pip check`: No broken requirements found.
- Repeat test run after installing all declared dependencies: 11/11 passed.
- Added Windows setup and launch scripts. Actual Windows hardware/installers are not accessible from the Linux project workspace, so Windows-specific installer execution is not yet verified.
